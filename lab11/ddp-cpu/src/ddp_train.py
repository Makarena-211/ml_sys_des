"""Стартовый проект DDP на CPU: реализуй четыре TODO."""

from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
import json
import math
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))
from data.make_data import make_data, feature_array


@dataclass(frozen=True)
class Config:
    n: int = 1001
    global_batch_size: int = 64
    epochs: int = 3
    seed: int = 2026
    lr: float = 0.1
    shuffle: bool = False
    drop_last: bool = False
    timeout_s: float = 30.0
    # Служебные пути назначает run; пользователь их не заполняет.
    init_method: str = ""
    output_dir: str = ""


def shard_indices(n, world_size, rank, drop_last, epoch, seed):
    """Верни list[int], повторяя DistributedSampler(shuffle=True).

    При n>=0, world_size>=1, 0<=rank<world_size и epoch>=0 используй
    torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)).
    Сначала построй ОБЩУЮ перестановку с одинаковым seed на всех рангах.
    Затем дополни её повторениями начала до ceil(n/R)*R либо обрежь
    до floor(n/R)*R. Верни positions[rank:total_size:R]. При n=0 — [].
    Неверные n/world_size/rank/epoch вызывают ValueError. Не вызывай
    DistributedSampler внутри этой функции: здесь реализуется его логика.
    """
    if (n < 0 or world_size < 1 or not 0 <= rank < world_size or epoch < 0):
        raise ValueError("Invalid sampler arguments")
    if n == 0:
        return []
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    total = (n // world_size if drop_last else math.ceil(n / world_size)) * world_size
    if drop_last:
        order = order[:total]
    elif total > n:
        order += (order * math.ceil((total - n) / n))[:total - n]
    return order[rank:total:world_size]


def global_metrics(local_counts):
    """Верни dict(correct:int, total:int, accuracy:float).

    local_counts=(correct,total), целые 0<=correct<=total. Создай int64
    тензор из двух счётчиков и, если группа создана, вызови all_reduce(SUM).
    Каждый ранг вызывает функцию один раз, даже при total=0. Без группы
    результат локальный. При глобальном total=0 accuracy=NaN.
    """
    correct, total = local_counts
    if (not isinstance(correct, (int, np.integer)) or
            not isinstance(total, (int, np.integer)) or
            not 0 <= correct <= total):
        raise ValueError("Invalid counts")
    counts = torch.tensor([correct, total], dtype=torch.int64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    correct, total = map(int, counts.tolist())
    return {"correct": correct, "total": total,
            "accuracy": correct / total if total else math.nan}


def train_worker(rank, world_size, config):
    """Обучи логистическую модель, запиши output_dir/rank-{rank}.pt.

    Создай gloo с config.init_method и таймаутом 10 с; уничтожь созданную
    группу в finally. Seed=config.seed, CPU float64, Linear(5,1), нулевые
    weight и bias, SGD(lr=config.lr), BCEWithLogitsLoss(reduction='mean').
    Для R>1 оберни модель в DistributedDataParallel; для R=1 оставь Linear.
    TensorDataset содержит (x,y,index). DistributedSampler использует
    config.shuffle/drop_last/seed, set_epoch вызывается ДО итерации loader.
    Локальный батч B/R, DataLoader(drop_last=False, num_workers=0).
    На каждом батче zero_grad, forward, backward, step. Сохраняй реально
    прочитанные индексы каждой эпохи, включая повторения.
    Оцени base-модель без DDP на indices=range(rank,n,R), порог logit>=0;
    вызови global_metrics. Сохрани dict: weights (6 float64, bias последним),
    metrics, local_counts, train_indices (list эпох со списками индексов).
    """
    created = False
    try:
        dist.init_process_group("gloo", init_method=config.init_method, rank=rank,
                                world_size=world_size, timeout=timedelta(seconds=10))
        created = True
        torch.manual_seed(config.seed)
        frame = make_data(config.n, config.seed)
        x = torch.from_numpy(feature_array(frame)).to(torch.float64)
        y = torch.tensor(frame.bought.to_numpy(), dtype=torch.float64).reshape(-1, 1)
        dataset = TensorDataset(x, y, torch.arange(config.n))
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                     shuffle=config.shuffle, seed=config.seed,
                                     drop_last=config.drop_last)
        loader = DataLoader(dataset, batch_size=config.global_batch_size // world_size,
                            sampler=sampler, drop_last=False, num_workers=0)
        base = nn.Linear(5, 1, dtype=torch.float64)
        nn.init.zeros_(base.weight)
        nn.init.zeros_(base.bias)
        model = DistributedDataParallel(base) if world_size > 1 else base
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
        train_indices = []
        for epoch in range(config.epochs):
            sampler.set_epoch(epoch)
            seen = []
            for features, labels, indices in loader:
                seen.extend(indices.tolist())
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(model(features), labels)
                loss.backward()
                optimizer.step()
            train_indices.append(seen)
        with torch.no_grad():
            indices = torch.arange(rank, config.n, world_size)
            logits = base(x[indices]).flatten()
            correct = int(((logits >= 0) == y[indices].flatten()).sum())
            local_counts = (correct, len(indices))
            metrics = global_metrics(local_counts)
            weights = torch.cat([p.detach().flatten() for p in base.parameters()])
        torch.save({"weights": weights, "metrics": metrics,
                    "local_counts": local_counts, "train_indices": train_indices},
                   Path(config.output_dir) / f"rank-{rank}.pt")
    finally:
        if created and dist.is_initialized():
            dist.destroy_process_group()


def run(world_size, config):
    """Запусти mp.spawn(train_worker, join=False), верни результаты рангов.

    Проверь R>=1, n>=R, B>=R, B%R=0, epochs>=1, lr>0, timeout_s>0.
    Через TemporaryDirectory и dataclasses.replace назначь config.init_method
    (file:// URI ещё не созданного rendezvous-файла) и output_dir.
    Ограничь ожидание spawn config.timeout_s; при превышении TimeoutError.
    В finally останови/дождись всех дочерних процессов, удали временные файлы.
    Читай записи через torch.load(weights_only=True). Верни dict:
    weights — тензор ранга 0; rank_weights — список тензоров всех рангов;
    metrics — глобальные метрики; local_counts — список пар;
    train_indices — [rank][epoch][index]; seconds — время всего run.
    """
    if (world_size < 1 or config.n < world_size or
            config.global_batch_size < world_size or
            config.global_batch_size % world_size != 0 or
            config.epochs < 1 or config.lr <= 0 or config.timeout_s <= 0):
        raise ValueError("Invalid training configuration")
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        local_config = replace(config, init_method=(path / "rendezvous").as_uri(),
                               output_dir=str(path))
        context = mp.spawn(train_worker, args=(world_size, local_config),
                           nprocs=world_size, join=False)
        try:
            deadline = started + config.timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("DDP workers exceeded the deadline")
                if context.join(timeout=min(remaining, 0.1)):
                    break
            records = [torch.load(path / f"rank-{rank}.pt", weights_only=True)
                       for rank in range(world_size)]
        finally:
            for child in context.processes:
                if child.is_alive():
                    child.terminate()
            for child in context.processes:
                child.join(timeout=1)
                if child.is_alive():
                    child.kill()
                    child.join()
    return {"weights": records[0]["weights"],
            "rank_weights": [r["weights"] for r in records],
            "metrics": records[0]["metrics"],
            "local_counts": [r["local_counts"] for r in records],
            "train_indices": [r["train_indices"] for r in records],
            "seconds": time.monotonic() - started}


def main():
    """Повтори основные опыты без записи артефактов."""
    single = run(1, Config(n=1000))
    double = run(2, Config(n=1000))
    odd = run(2, Config(shuffle=True))
    flattened = [i for rank in odd["train_indices"] for i in rank[0]]
    counts = odd["local_counts"]
    print(json.dumps({
        "seed": 2026,
        "n_odd": 1001,
        "seen_per_epoch": len(flattened),
        "unique_per_epoch": len(set(flattened)),
        "duplicates_per_epoch": len(flattened) - len(set(flattened)),
        "max_rank_weight_diff": float((odd["rank_weights"][0] - odd["rank_weights"][1]).abs().max()),
        "max_single_ddp_weight_diff": float((single["weights"] - double["weights"]).abs().max()),
        "odd_metrics": odd["metrics"],
        "local_counts": counts,
        "wrong_mean_rank_accuracy": sum(c / n for c, n in counts) / len(counts),
        "seconds_single": single["seconds"],
        "seconds_ddp_even": double["seconds"],
        "seconds_ddp_odd": odd["seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
