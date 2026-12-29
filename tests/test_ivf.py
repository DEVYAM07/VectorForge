"""Tests for ivf.py (FR4, FR5, FR6, FR7)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from vectorforge.bruteforce import BruteForceIndex
from vectorforge.ivf import IVFIndex
from vectorforge.metrics import top_k_indices


def _make_index(metric="cosine", n=500, d=16, nlist=10, seed=0):
    rng = np.random.default_rng(seed)
    # Clustered data so IVF has meaningful structure.
    centers = rng.normal(size=(nlist, d)).astype(np.float32) * 5.0
    points = []
    ids = []
    per_cluster = n // nlist
    for c in range(nlist):
        pts = rng.normal(loc=centers[c], scale=0.5, size=(per_cluster, d)).astype(np.float32)
        points.append(pts)
        for i in range(per_cluster):
            ids.append(f"{metric}_{c}_{i}")
    X = np.vstack(points)
    ivf = IVFIndex(dim=d, metric=metric, nlist=nlist, nprobe=nlist, random_state=seed)
    ivf.add_batch(ids, X)
    ivf.build()
    return ivf, X, ids


def test_gold_standard_invariant_all_metrics():
    """When nprobe == nlist, IVF recall@k == 1.0 vs BruteForce for all 3 metrics."""
    for metric in ["cosine", "euclidean", "dot"]:
        ivf, X, ids = _make_index(metric=metric, nlist=8)
        n = len(ids)
        bf = BruteForceIndex(dim=ivf.dim, metric=metric)
        bf.add_batch(ids, X)
        bf.build()

        rng = np.random.default_rng(1)
        queries = X[rng.choice(n, size=20, replace=False)]

        for q in queries:
            k = 10
            r_ivf = ivf.search(q, k=k, nprobe=ivf.effective_nlist)
            r_bf = bf.search(q, k=k)
            assert [r.id for r in r_ivf] == [r.id for r in r_bf], metric
            for a, b in zip(r_ivf, r_bf):
                assert abs(a.score - b.score) < 1e-4, metric


def test_recall_monotonic_in_nprobe():
    ivf, X, ids = _make_index(metric="cosine", nlist=16)
    n = len(ids)
    bf = BruteForceIndex(dim=ivf.dim, metric="cosine")
    bf.add_batch(ids, X)
    bf.build()

    rng = np.random.default_rng(2)
    queries = X[rng.choice(n, size=30, replace=False)]

    def recall(ivf_res, bf_res, k=10):
        bf_ids = set(r.id for r in bf_res[:k])
        ivf_ids = set(r.id for r in ivf_res[:k])
        return len(bf_ids & ivf_ids) / float(k)

    recalls = []
    for np_ in [1, 2, 4, 8, 16]:
        total = 0.0
        for q in queries:
            total += recall(ivf.search(q, k=10, nprobe=np_), bf.search(q, k=10))
        recalls.append(total / len(queries))
    # Monotonically non-decreasing.
    for i in range(1, len(recalls)):
        assert recalls[i] >= recalls[i - 1] - 1e-6, recalls
    # nprobe == nlist -> perfect recall.
    assert abs(recalls[-1] - 1.0) < 1e-6, recalls


def test_search_before_build_raises():
    ivf = IVFIndex(dim=4, metric="cosine")
    ivf.add("a", np.zeros(4, dtype=np.float32))
    with pytest.raises(RuntimeError):
        ivf.search(np.zeros(4, dtype=np.float32), k=1)


def test_save_load_roundtrip(tmp_path):
    ivf, X, ids = _make_index(metric="dot", nlist=8)
    out = tmp_path / "ivf_index"
    ivf.save(out)
    assert (out / "metadata.json").exists()
    assert (out / "index_data.npz").exists()

    loaded = IVFIndex.load(out)
    assert loaded.is_built
    assert loaded.effective_nlist == ivf.effective_nlist
    assert loaded.nprobe == ivf.nprobe
    assert len(loaded) == len(ivf)

    rng = np.random.default_rng(5)
    q = X[int(rng.integers(0, len(X)))]
    r1 = ivf.search(q, k=10, nprobe=ivf.effective_nlist)
    r2 = loaded.search(q, k=10, nprobe=loaded.effective_nlist)
    assert [r.id for r in r1] == [r.id for r in r2]
    for a, b in zip(r1, r2):
        assert abs(a.score - b.score) < 1e-5


def test_metadata_content(tmp_path):
    ivf, _, _ = _make_index(metric="cosine", nlist=8)
    ivf.save(tmp_path / "idx")
    meta = json.loads((tmp_path / "idx" / "metadata.json").read_text())
    assert meta["index_type"] == "ivf"
    assert meta["metric"] == "cosine"
    assert meta["nlist"] == 8
    assert meta["is_built"] is True
    assert len(meta["ids"]) == len(ivf)


def test_query_validation_and_empty():
    ivf, X, _ = _make_index(metric="cosine", nlist=8)
    # _make_index already built the index; store.vectors was freed after pack.
    with pytest.raises(ValueError):
        ivf.search(np.zeros(8, dtype=np.float32), k=5)  # wrong dim
    with pytest.raises(ValueError):
        ivf.search(np.array([np.nan] + [0.0] * 15, dtype=np.float32), k=5)

    # k larger than total candidates probed -> clamped to available candidates.
    results = ivf.search(X[0], k=100000, nprobe=1)
    assert len(results) <= X.shape[0]


def test_len_and_memory():
    ivf, X, ids = _make_index(metric="cosine", nlist=8)
    assert len(ivf) == len(ids)
    assert ivf.memory_usage_bytes() > 0


# ------------------------------------------------------------------ #
# Deterministic Top-K parity: Brute-Force vs IVF at nprobe == nlist
# ------------------------------------------------------------------ #
def _make_tied_corpus(n=18, d=8, n_dups=10, seed=11):
    """Corpus with an exact score tie that straddles the Top-K cutoff.

    ``n_dups`` vectors are identical to the unit query direction (so they tie at
    the best score under every metric) and ``k = n_dups // 2`` cuts through the
    tie group.  The remaining vectors score strictly worse.  n = 18 (< 30),
    suitable for nlist = nprobe = 10 (100% of the index scanned).
    """
    rng = np.random.default_rng(seed)
    q = rng.normal(size=d).astype(np.float32)
    q = q / np.linalg.norm(q)
    ids = [f"dup_{i}" for i in range(n_dups)] + [f"oth_{i}" for i in range(n - n_dups)]
    vecs = [q.copy() for _ in range(n_dups)]
    for _ in range(n - n_dups):
        v = rng.normal(size=d).astype(np.float32)
        nrm = np.linalg.norm(v)
        vecs.append(v / nrm if nrm > 0 else v)
    X = np.stack(vecs).astype(np.float32)
    return X, ids, q


def test_nprobe_eq_nlist_identical_ordered_topk_all_metrics():
    """nprobe == nlist: BF and IVF return identical ordered Top-K, recall@K == 1.0.

    An exact 10-way tie at the best score is cut by k=5, so without
    deterministic tie-breaking the two indexes can pick different members of the
    tied group (Recall@K < 1.0).  With the fix they agree exactly.
    """
    X, ids, q = _make_tied_corpus(n=18, d=8, n_dups=10, seed=11)
    k = 5  # cuts through the 10-way tied group

    for metric in ["cosine", "euclidean", "dot"]:
        ivf = IVFIndex(dim=X.shape[1], metric=metric, nlist=10, nprobe=10,
                       random_state=11)
        ivf.add_batch(ids, X)
        ivf.build()
        assert ivf.effective_nlist == 10

        bf = BruteForceIndex(dim=X.shape[1], metric=metric)
        bf.add_batch(ids, X)
        bf.build()

        r_ivf = ivf.search(q, k=k, nprobe=ivf.effective_nlist)
        r_bf = bf.search(q, k=k)

        ivf_ids = [r.id for r in r_ivf]
        bf_ids = [r.id for r in r_bf]

        # Identical candidates in the identical rank order.
        assert ivf_ids == bf_ids, f"{metric}: {ivf_ids} != {bf_ids}"
        # Recall@K == 1.0 (exhaustive scan + deterministic tie-breaking).
        assert len(set(ivf_ids) & set(bf_ids)) / float(k) == 1.0, metric
        # Tied group broken by ID ascending: dup_0 .. dup_4.
        assert ivf_ids == [f"dup_{i}" for i in range(k)], (metric, ivf_ids)
        # Returned scores are raw (not rounded by the tolerance).
        for a, b in zip(r_ivf, r_bf):
            assert abs(a.score - b.score) < 1e-4, metric

