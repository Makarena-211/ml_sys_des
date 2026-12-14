"""Lab 2: retrieval by embeddings — exact top-k against an IVF index.

Implement the functions marked TODO. Run the tests from the lab folder: pytest -q tests
"""
import json
import time

import numpy as np


def load(data_dir):
    items = np.load(f"{data_dir}/items.npy")
    queries = np.load(f"{data_dir}/queries.npy")
    items_meta = json.loads(open(f"{data_dir}/items_meta.json").read())
    queries_meta = json.loads(open(f"{data_dir}/queries_meta.json").read())
    return items, queries, items_meta, queries_meta


def check_compatible(index_meta, query_meta):
    """Check that an index and its queries use the same feature contract."""
    fields = ("encoder", "version", "dim", "metric")
    for field in fields:
        if field not in index_meta or field not in query_meta or index_meta[field] != query_meta[field]:
            raise ValueError(f"incompatible metadata field: {field}")


def normalize(X):
    """TODO: L2-normalized copy of X and a boolean mask of valid (non-zero, finite) rows.

    Invalid rows stay zero in the output and must never be returned by search.
    """
    values = np.asarray(X, dtype=float)
    if values.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional array")

    result = np.zeros_like(values, dtype=float)
    finite = np.isfinite(values).all(axis=1)
    norms = np.linalg.norm(np.where(finite[:, None], values, 0.0), axis=1)
    valid = finite & (norms > 0.0)
    result[valid] = values[valid] / norms[valid, None]
    return result, valid


def exact_topk(Q, X, k):
    """Return exact cosine neighbours, using item index as a deterministic tie-break."""
    if k < 0:
        raise ValueError("k must be non-negative")
    queries, query_valid = normalize(Q)
    items, item_valid = normalize(X)
    item_indices = np.flatnonzero(item_valid)
    limit = min(k, len(item_indices))
    output = []
    for query, valid in zip(queries, query_valid):
        if not valid or limit == 0:
            output.append(np.empty(0, dtype=int))
            continue
        scores = items[item_indices] @ query
        order = np.lexsort((item_indices, -scores))[:limit]
        output.append(item_indices[order].astype(int, copy=False))
    return np.asarray(output, dtype=object) if any(len(row) != limit for row in output) else np.asarray(output, dtype=int)


class IVFIndex:
    """Inverted file index: k-means clusters, a query scans only the nprobe closest clusters."""

    def __init__(self, n_lists=64, n_iter=10, seed=0):
        self.n_lists, self.n_iter, self.seed = n_lists, n_iter, seed

    def fit(self, X):
        """Build a spherical k-means IVF index over valid, normalized items."""
        normalized, valid = normalize(X)
        self.item_vectors = normalized
        self.valid_mask = valid
        self.item_indices = np.flatnonzero(valid)
        if len(self.item_indices) == 0:
            raise ValueError("cannot fit an index without valid vectors")
        if self.n_lists <= 0:
            raise ValueError("n_lists must be positive")

        rng = np.random.default_rng(self.seed)
        n_clusters = min(self.n_lists, len(self.item_indices))
        initial = rng.choice(self.item_indices, size=n_clusters, replace=False)
        centers = normalized[initial].copy()
        assignments = np.zeros(len(self.item_indices), dtype=int)

        for _ in range(max(0, self.n_iter)):
            scores = normalized[self.item_indices] @ centers.T
            assignments = np.argmax(scores, axis=1)
            new_centers = centers.copy()
            for cluster in range(n_clusters):
                members = normalized[self.item_indices[assignments == cluster]]
                if len(members):
                    mean = members.mean(axis=0)
                    norm = np.linalg.norm(mean)
                    if norm > 0 and np.isfinite(norm):
                        new_centers[cluster] = mean / norm
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers

        self.centers = centers
        self.n_clusters = n_clusters
        self.inverted_lists = [self.item_indices[assignments == i] for i in range(n_clusters)]
        return self

    def search(self, Q, k, nprobe=8):
        """Search only items stored in the closest ``nprobe`` clusters."""
        if not hasattr(self, "centers"):
            raise ValueError("index is not fitted")
        if k < 0:
            raise ValueError("k must be non-negative")
        queries, query_valid = normalize(Q)
        probe_count = min(max(1, int(nprobe)), self.n_clusters)
        results = []
        for query, valid in zip(queries, query_valid):
            if not valid or k == 0:
                results.append(np.empty(0, dtype=int))
                continue
            center_scores = self.centers @ query
            center_order = np.lexsort((np.arange(self.n_clusters), -center_scores))[:probe_count]
            candidates = np.concatenate([self.inverted_lists[i] for i in center_order])
            if len(candidates) == 0:
                results.append(np.empty(0, dtype=int))
                continue
            scores = self.item_vectors[candidates] @ query
            order = np.lexsort((candidates, -scores))[: min(k, len(candidates))]
            results.append(candidates[order].astype(int, copy=False))
        return results


def recall_at_k(approx, exact):
    """Mean fraction of exact neighbours recovered by the approximate result."""
    if len(exact) == 0:
        return 0.0
    recalls = []
    for approximate, expected in zip(approx, exact):
        expected_set = set(np.asarray(expected, dtype=int).tolist())
        if not expected_set:
            recalls.append(0.0)
            continue
        recalls.append(len(expected_set & set(np.asarray(approximate, dtype=int).tolist())) / len(expected_set))
    return float(np.mean(recalls))


def benchmark(items, queries, k=10, n_lists=64, nprobes=(1, 2, 4, 8, 16)):
    exact_start = time.perf_counter()
    exact = exact_topk(queries, items, k)
    exact_ms = (time.perf_counter() - exact_start) * 1000 / max(1, len(queries))
    fit_start = time.perf_counter()
    index = IVFIndex(n_lists=n_lists).fit(items)
    fit_ms = (time.perf_counter() - fit_start) * 1000
    rows = []
    for nprobe in nprobes:
        index.search(queries, k, nprobe)  # warm-up
        start = time.perf_counter()
        approx = index.search(queries, k, nprobe)
        ms = (time.perf_counter() - start) * 1000 / max(1, len(queries))
        rows.append({"nprobe": nprobe, "recall_at_k": round(recall_at_k(approx, exact), 4), "ms_per_query": round(ms, 3)})
    return {
        "k": k,
        "n_lists": n_lists,
        "n_queries": len(queries),
        "n_items": len(items),
        "exact_ms_per_query": round(exact_ms, 3),
        "fit_ms": round(fit_ms, 3),
        "rows": rows,
    }
