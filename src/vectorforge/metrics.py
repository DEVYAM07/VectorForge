"""FR2 - Similarity metrics and Top-K helpers (from scratch, NumPy only).

All distance/similarity functions are implemented with vectorized NumPy
operations. No faiss, sklearn, scipy, or similar libraries are used.

Supported forms:
    * 1-to-many: query (D,) vs matrix (N, D)  -> returns array of length N
    * 1-to-1:    query (D,) vs vector  (D,)   -> returns scalar
"""

from __future__ import annotations

import re
from typing import Literal

import numpy as np

MetricType = Literal["cosine", "euclidean", "dot"]

# Threshold below which a vector norm is treated as zero to avoid NaN / div-by-zero.
_ZERO_NORM = 1e-12

# Compiled once for the natural-ID sort key used in deterministic tie-breaking.
_DIGIT_SPLIT = re.compile(r"(\d+)")


def euclidean_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance between a query vector and every row of a matrix.

    Parameters
    ----------
    query:
        Query vector of shape (D,).
    matrix:
        Matrix of shape (N, D).

    Returns
    -------
    np.ndarray
        Array of shape (N,) with distances. Lower is better (0.0 == identical).
    """
    query = np.asarray(query, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    diff = matrix - query
    return np.sqrt(np.sum(diff * diff, axis=1))


def squared_euclidean_distance(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance via the expanded identity.

    Uses ``||q||^2 + ||v||^2 - 2(v.q)`` which is a fast matrix multiply.
    Small negative values caused by floating-point rounding are clamped to 0.0
    before returning (so a downstream ``sqrt`` never yields NaN).
    """
    query = np.asarray(query, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)

    query_sq = float(np.dot(query, query))
    matrix_sq = np.sum(matrix * matrix, axis=1)
    cross = matrix @ query

    dist_sq = query_sq + matrix_sq - 2.0 * cross
    np.maximum(dist_sq, 0.0, out=dist_sq)
    return dist_sq


def dot_product(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Dot product between a query vector and every row of a matrix.

    Higher is better.
    """
    query = np.asarray(query, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix @ query


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between a query vector and every row of a matrix.

    Zero-norm vectors (either side) yield a similarity of 0.0 instead of NaN.
    Range: [-1.0, 1.0]. Higher is better.
    """
    query = np.asarray(query, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)

    query_norm = float(np.sqrt(np.dot(query, query)))
    matrix_norms = np.sqrt(np.sum(matrix * matrix, axis=1))

    denom = query_norm * matrix_norms
    # Where denom is zero, fall back to 0.0 similarity to avoid NaN / div-by-zero.
    scores = np.zeros(matrix.shape[0], dtype=np.float32)
    np.divide(
        matrix @ query,
        denom,
        out=scores,
        where=denom > _ZERO_NORM,
    )
    return scores


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a matrix safely.

    Zero rows are left as zero (no NaN). Output dtype is float32.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.sqrt(np.sum(vectors * vectors, axis=1, keepdims=True))
    normalized = np.zeros_like(vectors)
    np.divide(vectors, norms, out=normalized, where=norms > _ZERO_NORM)
    return normalized


def compute_scores(
    query: np.ndarray,
    matrix: np.ndarray,
    metric: MetricType = "cosine",
) -> np.ndarray:
    """Unified scoring entry point dispatching to the chosen metric."""
    if metric == "euclidean":
        return euclidean_distance(query, matrix)
    if metric == "cosine":
        return cosine_similarity(query, matrix)
    if metric == "dot":
        return dot_product(query, matrix)
    raise ValueError(f"Unknown metric: {metric!r}")


def _natural_sort_key(s: str) -> list:
    """Natural sort key for a string.

    Splits on digit runs so numeric chunks compare as integers (``doc_2`` before
    ``doc_16``) while non-digit chunks compare as text.  Each element is a
    ``(kind, value)`` tuple where ``kind`` is ``0`` for numeric and ``1`` for
    text, so a numeric chunk is never compared against a text chunk (no
    ``TypeError`` from mixing ``int`` and ``str``).

    Leading-zero ties (``doc_02`` vs ``doc_2``) produce identical natural keys;
    the caller appends ``str(s)`` as a final deterministic fallback.
    """
    parts: list = []
    for chunk in _DIGIT_SPLIT.split(str(s)):
        if chunk == "":
            continue
        if chunk.isdigit():
            parts.append((0, int(chunk)))
        else:
            parts.append((1, chunk))
    return parts


def _id_sort_keys(ids: list | np.ndarray) -> list:
    """Canonical per-ID sort keys used for deterministic tie-breaking.

    Natural numeric ordering: ``doc_0``, ``doc_1``, ``doc_2``, ``doc_9``,
    ``doc_16`` (plain ``str`` ordering would wrongly place ``doc_16`` before
    ``doc_2``).  Pure integer IDs sort numerically; mixed prefixes compare by
    text then number; leading-zero ties fall back to the raw string so the
    ordering is always total and deterministic.

    Every key returned for a single call is comparable to every other key, so
    tuple comparison never raises ``TypeError``.  The result is independent of
    input order and of the index path that produced the IDs.
    """
    keys = []
    for vid in ids:
        s = str(vid)
        keys.append((_natural_sort_key(s), s))
    return keys


def rank_top_k(
    scores: np.ndarray,
    ids: list | np.ndarray,
    k: int,
    higher_is_better: bool,
    tolerance: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Top-K selection with float32-aware tie-breaking.

    The *returned* scores are the original (unrounded) float values -- rounding
    is applied **only** inside the comparison key so that float32 computation
    drift between equivalent code paths (e.g. Brute-Force vs IVF) does not
    split ties that should rank together.

    Sort key (ascending sort; negation flips direction for similarity):
        1. Primary   : ``round(float(score), tolerance)`` -- negated when
           ``higher_is_better`` so the best scores sort first.
        2. Secondary : ID ascending in *natural* order
           (``doc_0, doc_1, doc_2, doc_9, doc_16``; pure integer IDs sort
           numerically; mixed prefixes compare text then number).
        3. Tertiary  : original row index (guarantees a total order).

    ``k`` is clamped to ``[0, n]``.  Returns ``(selected_indices,
    selected_scores)`` aligned to the input ``scores`` array.

    Notes on precision
    ------------------
    float32 has about 7 significant decimal digits.  Brute-Force and IVF
    compute the same similarity through different op orderings (matvec then
    divide vs normalize then dot), so equal underlying scores can drift by up
    to roughly 1e-7 in absolute terms.  Rounding to 6 decimals (a 1e-6 grid)
    absorbs this drift while leaving genuinely distinct rankings -- whose gaps
    are normally far larger than 1e-6 on embedding data -- ordered by score.
    Ties (exact or float32-equivalent) are then broken deterministically by ID.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = int(scores.shape[0])
    k = max(0, min(int(k), n))
    if k == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    id_keys = _id_sort_keys(ids)
    primary = np.round(scores, decimals=tolerance)
    if higher_is_better:
        primary = -primary

    decorated = list(zip(primary.tolist(), id_keys, range(n)))
    decorated.sort(key=lambda item: (item[0], item[1], item[2]))

    selected_idx = np.array([item[2] for item in decorated[:k]], dtype=np.int64)
    selected_scores = scores[selected_idx]
    return selected_idx, selected_scores


def top_k_indices(
    scores: np.ndarray,
    k: int,
    higher_is_better: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the Top-K indices from a score array.

    Uses ``np.argpartition`` for O(N + K log K) selection then sorts only the
    Top-K candidates in best-first order.

    .. note::
        Ties are broken by original row index only (no ID information is
        available here).  For ID-aware deterministic ranking shared between
        Brute-Force and IVF, use :func:`rank_top_k` instead.

    Parameters
    ----------
    scores:
        1-D array of scores (length N).
    k:
        Number of top items to return (clamped to N).
    higher_is_better:
        If True (cosine/dot), largest scores are best.
        If False (euclidean), smallest scores are best.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (selected_indices, selected_scores) both length k (or 0 if k == 0).
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[0]
    k = max(0, min(int(k), n))
    if k == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    if higher_is_better:
        # Partition so that the k largest are at the end (indices n-k .. n-1).
        partitioned = np.argpartition(scores, n - k)
        top_idx = partitioned[n - k :]
        order = np.argsort(-scores[top_idx], kind="stable")
    else:
        # Partition so that the k smallest are at the front (indices 0 .. k-1).
        partitioned = np.argpartition(scores, k - 1)
        top_idx = partitioned[:k]
        order = np.argsort(scores[top_idx], kind="stable")

    selected_idx = top_idx[order]
    selected_scores = scores[selected_idx]
    return selected_idx, selected_scores
