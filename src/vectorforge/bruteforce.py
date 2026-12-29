"""FR3, FR5, FR6, FR7 - BruteForceIndex: exact flat baseline index.

Brute-force search computes the chosen metric between the query and *every*
stored vector (O(N*D)), guaranteeing 100% recall. For cosine similarity the
index caches only the 1-D row L2-norm array (shape ``(N,)``) on build() so the
raw (N, D) store is never duplicated. Cosine search then scores as
``(vectors @ q_unit) / max(norms, 1e-12)``, which is a single float32 matvec
plus an element-wise divide — no second (N, D) matrix is ever allocated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

from .base import BaseIndex, SearchResult
from .metrics import MetricType, compute_scores, rank_top_k
from .storage import VectorStore


class BruteForceIndex(BaseIndex):
    """Exact flat (brute-force) nearest-neighbor index."""

    def __init__(
        self,
        dim: int,
        metric: MetricType = "cosine",
    ) -> None:
        super().__init__(dim, metric)
        self.store = VectorStore(dim)
        # Cached per-row L2 norms (cosine only), shape (N,) float32.
        # Populated on build(); never a duplicate (N, D) matrix.
        self._norms: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #
    def add(self, vector_id: str | int, vector) -> None:
        self.store.add(vector_id, vector)

    def add_batch(self, vector_ids, vectors) -> None:
        self.store.add_batch(vector_ids, vectors)

    # ------------------------------------------------------------------ #
    # Build
    # ------------------------------------------------------------------ #
    def build(self) -> None:
        """Precompute per-row L2 norms for cosine (optional fast path).

        Only the 1-D norms array (N,) is cached; the raw (N, D) store is kept
        as the single canonical copy so memory is not doubled.
        """
        if len(self.store) == 0:
            self._norms = np.empty(0, dtype=np.float32)
            self.is_built = True
            return
        if self.metric == "cosine":
            norms = np.sqrt(np.sum(self.store.vectors * self.store.vectors, axis=1))
            self._norms = norms.astype(np.float32, copy=False)
        else:
            self._norms = None
        self.is_built = True

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(self, query, k: int = 10, **kwargs) -> list[SearchResult]:
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.dim:
            raise ValueError(
                f"Query must be a 1-D array of shape ({self.dim},), got {query.shape}"
            )
        if not np.all(np.isfinite(query)):
            raise ValueError("Query contains NaN or Inf values")

        n = len(self.store)
        if n == 0:
            return []

        # Choose search matrix: norms-based cosine, or raw vectors otherwise.
        if self.metric == "cosine" and self._norms is not None:
            q_norm_val = float(np.sqrt(np.dot(query, query)))
            if q_norm_val > 1e-12:
                q_unit = (query / q_norm_val).astype(np.float32, copy=False)
            else:
                q_unit = query
            # (N,) float32 matvec; zero-norm rows / zero query -> score 0.0.
            raw_scores = self.store.vectors @ q_unit
            scores = raw_scores / np.maximum(self._norms, 1e-12)
            scores = np.where(self._norms > 1e-12, scores, np.float32(0.0)).astype(
                np.float32, copy=False
            )
        else:
            scores = compute_scores(query, self.store.vectors, self.metric)
        higher_is_better = self.metric in ("cosine", "dot")
        # Deterministic Top-K with float32-aware tie-breaking (shared with IVF).
        idx, vals = rank_top_k(
            scores, self.store.idx_to_id, k, higher_is_better, tolerance=6
        )

        return [SearchResult(id=self.store.idx_to_id[int(i)], score=float(vals[j]))
                for j, i in enumerate(idx)]

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "index_type": "bruteforce",
            "dim": self.dim,
            "metric": self.metric,
            "ids": [str(vid) for vid in self.store.idx_to_id],
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        np.savez(path / "data.npz", vectors=self.store.vectors)

    @classmethod
    def load(cls, path: str | Path) -> "BruteForceIndex":
        path = Path(path)
        with open(path / "metadata.json") as f:
            metadata = json.load(f)
        if metadata["index_type"] != "bruteforce":
            raise ValueError(f"Not a bruteforce index: {metadata['index_type']}")
        data = np.load(path / "data.npz")
        vectors = data["vectors"].astype(np.float32)
        index = cls(dim=metadata["dim"], metric=metadata["metric"])
        ids = metadata["ids"]
        index.add_batch(ids, vectors)
        index.build()
        return index

    # ------------------------------------------------------------------ #
    # Memory / misc
    # ------------------------------------------------------------------ #
    def memory_usage_bytes(self) -> int:
        total = self.store.memory_usage_bytes()
        if self._norms is not None:
            total += self._norms.nbytes
        return int(total)

    def __len__(self) -> int:
        return len(self.store)
