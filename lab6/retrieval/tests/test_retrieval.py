import numpy as np
import pytest


@pytest.fixture(scope="module")
def lab(retrieval, data_dir):
    return retrieval.load(data_dir)


def test_normalize_marks_zero_rows(retrieval):
    X = np.array([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]])
    Xn, valid = retrieval.normalize(X)
    assert valid.tolist() == [True, False, True]
    assert np.allclose(Xn[0], [0.6, 0.8]) and np.allclose(Xn[2], [0.6, 0.8])
    assert np.allclose(Xn[1], [0.0, 0.0])


def test_exact_topk_uses_cosine_not_length(retrieval):
    X = np.array([[0.9, 0.1], [8.0, 2.0], [0.0, 1.0]])  # item 1 is long but points away from q
    q = np.array([[1.0, 0.0]])
    assert retrieval.exact_topk(q, X, 2)[0].tolist() == [0, 1]


def test_exact_topk_ties_and_zero_vectors(retrieval):
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    top = retrieval.exact_topk(np.array([[1.0, 0.0]]), X, 3)[0].tolist()
    assert top == [1, 2, 3]  # equal cosine for 1 and 2: smaller id first; zero vector 0 never returned


def test_recall_at_k(retrieval):
    assert retrieval.recall_at_k([[0, 2]], [[0, 1]]) == 0.5
    assert retrieval.recall_at_k([[0, 1], [5, 6]], [[1, 0], [5, 7]]) == 0.75


def test_check_compatible(retrieval):
    meta = {"encoder": "shoe-encoder", "version": "v3", "dim": 64, "metric": "cosine"}
    retrieval.check_compatible(meta, dict(meta))
    for key, value in [("version", "v4"), ("dim", 128), ("metric", "dot")]:
        with pytest.raises(ValueError):
            retrieval.check_compatible(meta, {**meta, key: value})


def test_lab_data_compatible_and_zero_rows_excluded(retrieval, lab):
    items, queries, items_meta, queries_meta = lab
    retrieval.check_compatible(items_meta, queries_meta)
    exact = retrieval.exact_topk(queries[:50], items, 10)
    zero = np.flatnonzero(np.linalg.norm(items, axis=1) == 0)
    assert len(zero) == 7 and not np.isin(exact, zero).any()


def test_ivf_recall_grows_with_nprobe(retrieval, lab):
    items, queries, _, _ = lab
    exact = retrieval.exact_topk(queries, items, 10)
    index = retrieval.IVFIndex(n_lists=64, seed=0).fit(items)
    recalls = [retrieval.recall_at_k(index.search(queries, 10, nprobe), exact) for nprobe in (1, 4, 16)]
    assert recalls[0] < recalls[1] < recalls[2]
    assert recalls[2] >= 0.95
    assert retrieval.recall_at_k(index.search(queries, 10, 64), exact) == pytest.approx(1.0)
