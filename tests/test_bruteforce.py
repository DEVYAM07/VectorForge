"""Tests for bruteforce.py (FR3, FR5, FR6, FR7)."""

import json
from pathlib import Path

import numpy as np
import pytest

from vectorforge.bruteforce import BruteForceIndex
from vectorforge.metrics import compute_scores


def _make_store(metric="cosine", seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(50, 16)).astype(np.float32)
    # Make the first vector closest to a known query for exact retrieval.
    query = vectors[0].copy()
    ids = [f"id_{i}" for i in range(50)]
    index = BruteForceIndex(dim=16, metric=metric)
    index.add_batch(ids, vectors)
    index.build()
    return index, query, ids


def test_exact_retrieval_all_metrics():
    for metric in ["cosine", "euclidean", "dot"]:
        index, query, ids = _make_store(metric=metric)
        results = index.search(query, k=5)

        # Ground truth computed directly via metrics.py.
        search_matrix = index.store.vectors
        expected_scores = compute_scores(query, search_matrix, metric)
        higher_is_better = metric in ("cosine", "dot")
        k = 5
        n = expected_scores.shape[0]
        k = min(k, n)
        if higher_is_better:
            expected_idx = np.argsort(-expected_scores, kind="stable")[:k]
        else:
            expected_idx = np.argsort(expected_scores, kind="stable")[:k]
        expected_ids = [ids[i] for i in expected_idx]

        assert [r.id for r in results] == expected_ids
        for r, ei in zip(results, expected_idx):
            assert abs(r.score - float(expected_scores[ei])) < 1e-4


def test_top_k_ordering_and_count():
    index, query, _ = _make_store(metric="euclidean")
    results = index.search(query, k=10)
    assert len(results) == 10
    scores = [r.score for r in results]
    # Euclidean: best (smallest) first.
    assert scores == sorted(scores)


def test_k_larger_than_n():
    index, query, _ = _make_store(metric="cosine")
    results = index.search(query, k=1000)
    assert len(results) == 50


def test_empty_index():
    index = BruteForceIndex(dim=4, metric="cosine")
    index.build()
    assert index.search(np.zeros(4, dtype=np.float32), k=5) == []


def test_query_validation():
    index, _, _ = _make_store(metric="cosine")
    with pytest.raises(ValueError):
        index.search(np.zeros(8, dtype=np.float32), k=5)  # wrong dim
    with pytest.raises(ValueError):
        index.search(np.array([np.nan, 1.0] + [0.0] * 14, dtype=np.float32), k=5)


def test_save_load_roundtrip(tmp_path):
    index, query, ids = _make_store(metric="dot")
    out = tmp_path / "bf_index"
    index.save(out)
    assert (out / "metadata.json").exists()
    assert (out / "data.npz").exists()

    loaded = BruteForceIndex.load(out)
    assert loaded.dim == index.dim
    assert loaded.metric == index.metric
    assert len(loaded) == len(index)

    r1 = index.search(query, k=5)
    r2 = loaded.search(query, k=5)
    assert [r.id for r in r1] == [r.id for r in r2]
    for a, b in zip(r1, r2):
        assert abs(a.score - b.score) < 1e-5


def test_metadata_content(tmp_path):
    index, _, _ = _make_store(metric="cosine")
    index.save(tmp_path / "idx")
    meta = json.loads((tmp_path / "idx" / "metadata.json").read_text())
    assert meta["index_type"] == "bruteforce"
    assert meta["dim"] == 16
    assert meta["metric"] == "cosine"
    assert len(meta["ids"]) == 50


def test_len_and_memory():
    index, _, _ = _make_store(metric="cosine")
    assert len(index) == 50
    assert index.memory_usage_bytes() > 0
