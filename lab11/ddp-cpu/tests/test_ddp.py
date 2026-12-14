"""Проверки данных, реальных обновлений и агрегации метрик на двух CPU."""

from collections import Counter
from dataclasses import replace
import math
import multiprocessing
import time

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DistributedSampler

from data.make_data import make_data, feature_array


def test_data_is_deterministic():
    frame = make_data()
    pd.testing.assert_frame_equal(frame, make_data())
    assert len(frame) == 1001 and frame.impression_id.is_unique
    assert not frame.bought.equals(make_data(seed=2027).bought)
    assert set(frame.bought) == {0, 1}
    assert frame.loc[0, ["user_id", "product_id", "price_rub", "discount"]].tolist() == ["u17", "p42", 6000, 0.25]
    assert feature_array(frame).shape == (1001, 5)


@pytest.mark.parametrize("n,world_size", [(1001, 2), (11, 3), (2, 5), (0, 2), (12, 3)])
@pytest.mark.parametrize("drop_last", [False, True])
def test_shards_match_sampler_and_account_for_tail(training, n, world_size, drop_last):
    shards = [training.shard_indices(n, world_size, rank, drop_last, 3, 2026)
              for rank in range(world_size)]
    for rank, shard in enumerate(shards):
        sampler = DistributedSampler(range(n), num_replicas=world_size, rank=rank,
                                     seed=2026, drop_last=drop_last)
        sampler.set_epoch(3)
        assert shard == list(sampler)
    counts = Counter(i for shard in shards for i in shard)
    total = (n // world_size if drop_last else math.ceil(n / world_size)) * world_size
    assert sum(counts.values()) == total
    assert len({len(shard) for shard in shards}) == 1
    if drop_last:
        assert all(count == 1 for count in counts.values())
        assert n - len(counts) == n % world_size
    else:
        assert set(counts) == set(range(n))
        assert sum(count - 1 for count in counts.values()) == total - n


def test_epoch_order_is_common_deterministic_and_changes(training):
    def interleave(epoch):
        shards = [training.shard_indices(1001, 2, r, False, epoch, 2026) for r in range(2)]
        return [i for pair in zip(*shards) for i in pair]
    first = interleave(0)
    assert first == interleave(0)
    assert first != interleave(1)
    expected = torch.randperm(1001, generator=torch.Generator().manual_seed(2026)).tolist()
    assert first == expected + expected[:1]


def test_missing_set_epoch_repeats_order(training):
    # Фиксируем именно ошибку: две итерации без set_epoch — одна перестановка.
    sampler = DistributedSampler(range(1001), num_replicas=2, rank=0, seed=2026)
    first = list(sampler)
    assert first == list(sampler)
    sampler.set_epoch(1)
    assert first != list(sampler)
    assert list(sampler) == training.shard_indices(1001, 2, 0, False, 1, 2026)


@pytest.mark.parametrize("args", [(-1, 2, 0, False, 0, 1), (3, 0, 0, False, 0, 1),
                                 (3, 2, 2, False, 0, 1), (3, 2, 0, False, -1, 1)])
def test_invalid_shards(training, args):
    with pytest.raises(ValueError):
        training.shard_indices(*args)


def test_weights_are_synced_and_training_really_updates(runs):
    for name in ("double", "odd", "dropped"):
        a, b = runs[name]["rank_weights"]
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
        assert float(a.abs().max()) > 0.05
        config = runs["even_config" if name == "double" else "odd_config"]
        frame = make_data(config.n, config.seed)
        x = torch.from_numpy(feature_array(frame))
        y = torch.tensor(frame.bought.to_numpy(), dtype=torch.float64)
        loss = nn.functional.binary_cross_entropy_with_logits(x @ a[:-1] + a[-1], y)
        assert float(loss) < math.log(2) - 0.03


def test_ddp_matches_one_process_at_same_global_batch(runs):
    torch.testing.assert_close(runs["single"]["weights"], runs["double"]["weights"],
                               rtol=1e-10, atol=1e-12)


def test_training_trace_includes_padding_and_set_epoch(training, runs):
    result = runs["odd"]
    config = runs["odd_config"]
    for epoch in range(config.epochs):
        shards = [rank[epoch] for rank in result["train_indices"]]
        for rank, shard in enumerate(shards):
            assert shard == training.shard_indices(config.n, 2, rank, False, epoch, config.seed)
        counts = Counter(i for shard in shards for i in shard)
        assert set(counts) == set(range(1001))
        assert sum(counts.values()) == 1002 and sum(v - 1 for v in counts.values()) == 1
    assert result["train_indices"][0][0] != result["train_indices"][0][1]
    for rank in runs["double"]["train_indices"]:
        assert rank[0] == rank[1]  # shuffle=False: порядок намеренно фиксирован.


@pytest.mark.parametrize("name", ["odd", "dropped"])
def test_odd_ddp_matches_serial_on_same_stream(runs, name):
    # Независимый однопроцессный расчёт на том же дополненном/обрезанном потоке.
    config = runs["odd_config"]
    frame = make_data(config.n, config.seed)
    x = torch.from_numpy(feature_array(frame))
    y = torch.tensor(frame.bought.to_numpy(), dtype=torch.float64).reshape(-1, 1)
    model = nn.Linear(5, 1, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
    for epoch in range(config.epochs):
        order = torch.randperm(config.n, generator=torch.Generator().manual_seed(config.seed + epoch)).tolist()
        if name == "odd":
            order.append(order[0])
        else:
            order = order[:1000]
        for start in range(0, len(order), config.global_batch_size):
            ix = order[start:start + config.global_batch_size]
            optimizer.zero_grad(set_to_none=True)
            nn.functional.binary_cross_entropy_with_logits(model(x[ix]), y[ix]).backward()
            optimizer.step()
    expected = torch.cat([p.detach().flatten() for p in model.parameters()])
    torch.testing.assert_close(runs[name]["weights"], expected, rtol=1e-10, atol=1e-12)


def test_training_drop_last_omits_exactly_one_row(training, runs):
    result = runs["dropped"]
    for epoch in range(3):
        seen = [i for rank in result["train_indices"] for i in rank[epoch]]
        assert len(seen) == len(set(seen)) == 1000
        assert len(set(range(1001)) - set(seen)) == 1
        for rank in range(2):
            assert result["train_indices"][rank][epoch] == training.shard_indices(1001, 2, rank, True, epoch, 2026)
    assert result["metrics"]["total"] == 1001  # Хвост обучения всё равно входит в оценку.


def test_global_metrics_use_counts_and_original_population(runs):
    result = runs["odd"]
    frame = make_data()
    weights = result["weights"].numpy()
    predicted = feature_array(frame) @ weights[:-1] + weights[-1] >= 0
    correct = int((predicted == frame.bought.to_numpy()).sum())
    assert result["metrics"]["total"] == 1001
    assert result["metrics"]["correct"] == correct
    assert result["metrics"]["accuracy"] == correct / 1001
    assert [n for _, n in result["local_counts"]] == [501, 500]
    for rank, (c, n) in enumerate(result["local_counts"]):
        assert c == int((predicted[rank::2] == frame.bought.to_numpy()[rank::2]).sum())
    wrong = np.mean([c / n for c, n in result["local_counts"]])
    assert abs(wrong - correct / 1001) > 1e-8


def test_global_metrics_without_group_and_empty_population(training):
    assert training.global_metrics((9, 10)) == {"correct": 9, "total": 10, "accuracy": 0.9}
    assert math.isnan(training.global_metrics((0, 0))["accuracy"])
    with pytest.raises(ValueError):
        training.global_metrics((2, 1))


@pytest.mark.parametrize("changes", [{"global_batch_size": 63}, {"n": 1},
                                      {"epochs": 0}, {"timeout_s": 0}, {"lr": 0}])
def test_invalid_training_config(training, changes):
    with pytest.raises(ValueError):
        training.run(2, replace(training.Config(), **changes))


def test_spawn_deadline_cleans_up_children(training):
    before = {p.pid for p in multiprocessing.active_children()}
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        training.run(2, training.Config(timeout_s=0.001))
    assert time.monotonic() - started < 8
    assert {p.pid for p in multiprocessing.active_children()} <= before
