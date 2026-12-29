"""Tests for metrics.py (FR2)."""

import numpy as np
import pytest

from vectorforge.metrics import (
    MetricType,
    cosine_similarity,
    compute_scores,
    dot_product,
    euclidean_distance,
    normalize_vectors,
    squared_euclidean_distance,
    top_k_indices,
    rank_top_k,
)


def _approx(a, b, tol=1e-5):
    return abs(float(np.asarray(a).item()) - float(b)) <= tol


# ------------------------------------------------------------------ #
# Euclidean
# ------------------------------------------------------------------ #
def test_euclidean_distance_1_to_many():
    q = np.array([1.0, 2.0], dtype=np.float32)
    m = np.array([[1.0, 2.0], [4.0, 6.0], [0.0, 0.0]], dtype=np.float32)
    d = euclidean_distance(q, m)
    assert d.shape == (3,)
    assert _approx(d[0], 0.0)
    assert _approx(d[1], 5.0)  # sqrt(3^2 + 4^2)
    assert _approx(d[2], np.sqrt(5.0))


def test_euclidean_distance_1_to_1():
    q = np.array([3.0, 4.0], dtype=np.float32)
    v = np.array([0.0, 0.0], dtype=np.float32)
    assert _approx(euclidean_distance(q, v), 5.0)


def test_squared_euclidean_distance():
    q = np.array([1.0, 1.0], dtype=np.float32)
    m = np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32)
    d2 = squared_euclidean_distance(q, m)
    assert _approx(d2[0], 0.0)
    assert _approx(d2[1], 2.0)
    # No negative values (rounding clamp).
    assert np.all(d2 >= 0.0)


# ------------------------------------------------------------------ #
# Dot product
# ------------------------------------------------------------------ #
def test_dot_product():
    q = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    d = dot_product(q, m)
    assert _approx(d[0], 1.0)
    assert _approx(d[1], 2.0)
    assert _approx(d[2], 6.0)


# ------------------------------------------------------------------ #
# Cosine
# ------------------------------------------------------------------ #
def test_cosine_similarity():
    q = np.array([1.0, 0.0], dtype=np.float32)
    m = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    s = cosine_similarity(q, m)
    assert _approx(s[0], 1.0)
    assert _approx(s[1], 0.0)
    assert _approx(s[2], -1.0)
    assert _approx(s[3], 1.0)


def test_cosine_zero_vector_safe():
    q = np.array([0.0, 0.0], dtype=np.float32)
    m = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    s = cosine_similarity(q, m)
    assert not np.any(np.isnan(s))
    assert _approx(s[0], 0.0)
    assert _approx(s[1], 0.0)


# ------------------------------------------------------------------ #
# normalize_vectors
# ------------------------------------------------------------------ #
def test_normalize_vectors():
    m = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    n = normalize_vectors(m)
    norms = np.linalg.norm(n, axis=1)
    assert _approx(norms[0], 1.0)
    assert _approx(norms[1], 0.0)  # zero row stays zero
    assert _approx(norms[2], 1.0)  # unit norm after normalization
    assert not np.any(np.isnan(n))


# ------------------------------------------------------------------ #
# compute_scores dispatch
# ------------------------------------------------------------------ #
def test_compute_scores_dispatch():
    q = np.array([1.0, 0.0], dtype=np.float32)
    m = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert np.allclose(compute_scores(q, m, "euclidean"), euclidean_distance(q, m))
    assert np.allclose(compute_scores(q, m, "cosine"), cosine_similarity(q, m))
    assert np.allclose(compute_scores(q, m, "dot"), dot_product(q, m))
    with pytest.raises(ValueError):
        compute_scores(q, m, "invalid")  # type: ignore[arg-type]


# ------------------------------------------------------------------ #
# top_k_indices
# ------------------------------------------------------------------ #
def test_top_k_euclidean_ordering():
    scores = np.array([5.0, 1.0, 3.0, 2.0, 4.0], dtype=np.float32)
    idx, vals = top_k_indices(scores, k=3, higher_is_better=False)
    assert len(idx) == 3
    assert np.allclose(vals, np.sort(vals))  # ascending (best first)
    assert vals[0] == 1.0 and vals[1] == 2.0 and vals[2] == 3.0
    # Correct ids.
    assert set(idx.tolist()) == {1, 3, 2}


def test_top_k_cosine_ordering():
    scores = np.array([0.1, 0.9, 0.5, 0.3], dtype=np.float32)
    idx, vals = top_k_indices(scores, k=2, higher_is_better=True)
    assert len(idx) == 2
    assert vals[0] >= vals[1]  # descending (best first)
    assert set(idx.tolist()) == {1, 2}


def test_top_k_clamping_and_zero():
    scores = np.array([1.0, 2.0], dtype=np.float32)
    idx, vals = top_k_indices(scores, k=100, higher_is_better=True)
    assert len(idx) == 2
    idx0, vals0 = top_k_indices(scores, k=0, higher_is_better=True)
    assert len(idx0) == 0 and len(vals0) == 0


def test_top_k_single_element():
    scores = np.array([42.0], dtype=np.float32)
    idx, vals = top_k_indices(scores, k=1, higher_is_better=False)
    assert len(idx) == 1 and idx[0] == 0 and _approx(vals[0], 42.0)


# ------------------------------------------------------------------ #
# rank_top_k (deterministic tie-breaking)
# ------------------------------------------------------------------ #
def _ids(n):
    return [f"id_{i}" for i in range(n)]


def test_rank_top_k_exact_ties_broken_by_id_ascending():
    # Exact tie across all scores -> pure ID ascending order.
    scores = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    ids = ["id_2", "id_0", "id_1"]
    idx, _ = rank_top_k(scores, ids, k=3, higher_is_better=True)
    assert [ids[i] for i in idx.tolist()] == ["id_0", "id_1", "id_2"]


def test_rank_top_k_score_then_id():
    # Primary by score (descending), ties by ID ascending.
    scores = np.array([0.5, 0.9, 0.9, 0.1], dtype=np.float32)
    idx, _ = rank_top_k(scores, ["z", "b", "a", "m"], k=4, higher_is_better=True)
    # 0.9 group: id_a (idx2) before id_b (idx1); then id_z (idx0); then id_m (idx3).
    assert [idx[0], idx[1]] == [2, 1]
    assert idx[2] == 0 and idx[3] == 3


def test_rank_top_k_near_ties_float32_noise_grouped_by_id():
    # Two scores differing only by ~1e-7 (float32 noise) must rank together and
    # be broken by ID, not by the noise direction.
    scores = np.array([0.5, 0.5000001], dtype=np.float32)  # id_0 vs id_1 differ by 1e-7
    idx, _ = rank_top_k(scores, ["id_1", "id_0"], k=2, higher_is_better=True, tolerance=6)
    # Both round to 0.5 -> ID ascending: id_0 (idx1) before id_1 (idx0).
    assert idx.tolist() == [1, 0]


def test_rank_top_k_euclidean_ascending_ties_by_id():
    # Distance metric: lower score better; ties by ID ascending.
    scores = np.array([3.0, 1.0, 1.0, 2.0], dtype=np.float32)
    idx, vals = rank_top_k(scores, ["d", "b", "a", "c"], k=4, higher_is_better=False)
    assert vals.tolist() == [1.0, 1.0, 2.0, 3.0]
    # The two 1.0 ties: id_a (idx2) before id_b (idx1).
    assert idx.tolist() == [2, 1, 3, 0]


def test_rank_top_k_tie_straddles_cutoff():
    # Ranks k-1, k, k+1 all tied -> deterministic membership independent of
    # input order / argpartition.
    scores = np.array([0.9, 0.8, 0.5, 0.5, 0.5, 0.4], dtype=np.float32)
    ids = ["a", "b", "tied_c", "tied_a", "tied_b", "d"]
    idx, _ = rank_top_k(scores, ids, k=3, higher_is_better=True)
    # Top-2 are a(0.9), b(0.8); rank 3 is one of the 0.5 ties -> id "tied_a".
    assert ids[idx[0]] == "a" and ids[idx[1]] == "b" and ids[idx[2]] == "tied_a"


def test_rank_top_k_clamping_and_zero():
    scores = np.array([1.0, 2.0], dtype=np.float32)
    idx, vals = rank_top_k(scores, ["x", "y"], k=100, higher_is_better=True)
    assert len(idx) == 2
    idx0, vals0 = rank_top_k(scores, ["x", "y"], k=0, higher_is_better=True)
    assert len(idx0) == 0 and len(vals0) == 0


def test_rank_top_k_int_ids_sorted_numerically():
    scores = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    idx, _ = rank_top_k(scores, [9, 1, 5], k=3, higher_is_better=True)
    assert idx.tolist() == [1, 2, 0]  # 1, 5, 9


def test_rank_top_k_returns_unrounded_scores():
    # Returned scores are the raw values, never rounded by the tolerance.
    scores = np.array([0.3368154, 0.3368152], dtype=np.float32)
    idx, vals = rank_top_k(scores, ["a", "b"], k=2, higher_is_better=True, tolerance=6)
    assert vals[0] == float(scores[0]) and vals[1] == float(scores[1])


def test_rank_top_k_natural_order_doc_ids():
    # Natural numeric order: doc_2 must precede doc_16 (plain str would not).
    scores = np.array([0.2914] * 5, dtype=np.float32)
    ids = ["doc_0", "doc_1", "doc_16", "doc_2", "doc_9"]
    idx, _ = rank_top_k(scores, ids, k=5, higher_is_better=True)
    assert [ids[i] for i in idx.tolist()] == ["doc_0", "doc_1", "doc_2", "doc_9", "doc_16"]


def test_rank_top_k_pure_int_ids_natural():
    # Pure integer IDs sort numerically: 2 before 16.
    scores = np.array([0.5, 0.5], dtype=np.float32)
    idx, _ = rank_top_k(scores, [16, 2], k=2, higher_is_better=True)
    assert idx.tolist() == [1, 0]  # id 2 (idx1) before id 16 (idx0)


def test_rank_top_k_leading_zero_deterministic():
    # Leading-zero ties collapse in the natural key and fall back to raw str.
    scores = np.array([0.5, 0.5], dtype=np.float32)
    idx, _ = rank_top_k(scores, ["doc_02", "doc_2"], k=2, higher_is_better=True)
    # Deterministic total order; doc_02 < doc_2 via the str fallback.
    assert idx.tolist() == [0, 1]


def test_rank_top_k_mixed_prefixes():
    # Mixed prefixes compare by text then number: doc_2 before paper_1.
    scores = np.array([0.5, 0.5], dtype=np.float32)
    idx, _ = rank_top_k(scores, ["paper_1", "doc_2"], k=2, higher_is_better=True)
    assert idx.tolist() == [1, 0]  # doc_2 (idx1) before paper_1 (idx0)


def test_rank_top_k_natural_tie_straddles_cutoff_recall_one():
    # A tie straddling the rank-k cutoff is broken by natural ID; BF and IVF
    # would agree, and recall@K stays 1.0 when the full pool is ranked.
    scores = np.array([0.9, 0.8, 0.5, 0.5, 0.5, 0.4], dtype=np.float32)
    ids = ["doc_16", "doc_2", "doc_9", "doc_0", "doc_1", "doc_3"]
    idx, _ = rank_top_k(scores, ids, k=3, higher_is_better=True)
    assert ids[idx[0]] == "doc_16" and ids[idx[1]] == "doc_2"
    # Rank 3 is the first of the 0.5 ties in natural order: doc_0.
    assert ids[idx[2]] == "doc_0"


