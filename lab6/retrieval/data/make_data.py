"""Generate synthetic item and query embeddings for lab 2. Run from the lab folder: python data/make_data.py."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)
N_ITEMS, N_QUERIES, DIM, N_TOPICS = 20_000, 300, 64, 80

topics = rng.normal(size=(N_TOPICS, DIM))
topic_of_item = rng.integers(0, N_TOPICS, N_ITEMS)
items = topics[topic_of_item] + 1.5 * rng.normal(size=(N_ITEMS, DIM))
items *= rng.uniform(0.5, 3.0, size=(N_ITEMS, 1))  # lengths differ: popularity leaks into the norm
broken = rng.choice(N_ITEMS, size=7, replace=False)
items[broken] = 0.0  # failed encoder calls produced zero vectors

topic_of_query = rng.integers(0, N_TOPICS, N_QUERIES)
queries = topics[topic_of_query] + 1.5 * rng.normal(size=(N_QUERIES, DIM))

np.save(OUT / "items.npy", items.astype(np.float32))
np.save(OUT / "queries.npy", queries.astype(np.float32))
meta = {"encoder": "shoe-encoder", "version": "v3", "dim": DIM, "metric": "cosine"}
(OUT / "items_meta.json").write_text(json.dumps(meta) + "\n")
(OUT / "queries_meta.json").write_text(json.dumps(meta) + "\n")
print(items.shape, queries.shape, "zero rows:", sorted(broken.tolist()))
