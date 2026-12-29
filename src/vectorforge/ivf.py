"""FR4, FR5, FR6, FR7 - IVFIndex: Inverted File Index with CSR-packed lists.

Builds a from-scratch K-Means centroid quantizer, then partitions stored
vectors into contiguous inverted lists (one per cluster) for cache-friendly
coarse-to-fine search. No faiss, sklearn, scipy, or similar libraries used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

from .base import BaseIndex, SearchResult
from .kmeans import KMeans
from .metrics import MetricType, compute_scores, normalize_vectors, rank_top_k, top_k_indices
from .storage import VectorStore

InitMethod = Literal["kmeans++", "random"]


class IVFIndex(BaseIndex):
    """Inverted File Index (IVF) with CSR-style packed inverted lists.

    Layout after :meth:`build`:
        * ``centroids``:           (effective_nlist, D) float32
        * ``packed_vectors``:      (N, D) float32, rows sorted by cluster id
        * ``packed_indices``:      (N,) int32, packed-row -> index into idx_to_id
        * ``list_offsets``:        (effective_nlist + 1,) int64 CSR offsets
    """

    def __init__(
        self,
        dim: int,
        metric: MetricType = "cosine",
        nlist: int = 64,
        nprobe: int = 8,
        max_iters: int = 25,
        init: InitMethod = "kmeans++",
        random_state: int | None = 42,
    ) -> None:
        super().__init__(dim, metric)
        if nlist <= 0:
            raise ValueError("nlist must be a positive integer")
        if nprobe <= 0:
            raise ValueError("nprobe must be a positive integer")
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.max_iters = int(max_iters)
        self.init = init
        self.random_state = random_state

        self.store = VectorStore(dim)
        self.effective_nlist: int = 0
        self.centroids: np.ndarray | None = None
        self.packed_vectors: np.ndarray | None = None
        self.packed_indices: np.ndarray | None = None
        self.list_offsets: np.ndarray | None = None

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
        n = len(self.store)
        if n == 0:
            raise ValueError("Cannot build IVF index on an empty VectorStore")
        self.effective_nlist = min(self.nlist, n)

        data = self.store.vectors  # (N, D) float32

        # Fit from-scratch K-Means (spherical if cosine/dot).
        kmeans = KMeans(
            n_clusters=self.effective_nlist,
            metric=self.metric,
            max_iters=self.max_iters,
            init=self.init,
            random_state=self.random_state,
        )
        kmeans.fit(data)
        self.centroids = kmeans.centroids_.astype(np.float32, copy=False)
        labels = kmeans.labels_.astype(np.int32, copy=False)

        # Sort rows by cluster id and pack into contiguous arrays.
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        sorted_vectors = data[order]
        sorted_indices = np.arange(n, dtype=np.int32)[order]

        # CSR offsets: cluster c occupies [list_offsets[c], list_offsets[c+1]).
        counts = np.bincount(sorted_labels, minlength=self.effective_nlist).astype(np.int64)
        list_offsets = np.zeros(self.effective_nlist + 1, dtype=np.int64)
        np.cumsum(counts, out=list_offsets[1:])

        # For cosine, store L2-normalized vectors (search space is the unit sphere).
        if self.metric == "cosine":
            packed_vectors = normalize_vectors(sorted_vectors)
        else:
            packed_vectors = sorted_vectors.astype(np.float32, copy=False)

        self.packed_vectors = np.ascontiguousarray(packed_vectors, dtype=np.float32)
        self.packed_indices = sorted_indices
        self.list_offsets = list_offsets
        self.is_built = True

        # Free the raw duplicate: packed_vectors is now the canonical storage.
        self.store.vectors = np.empty((0, self.dim), dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(self, query, k: int = 10, nprobe: int | None = None) -> list[SearchResult]:
        if not self.is_built:
            raise RuntimeError("IVFIndex must be built before searching. Call build() first.")

        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.dim:
            raise ValueError(
                f"Query must be a 1-D array of shape ({self.dim},), got {query.shape}"
            )
        if not np.all(np.isfinite(query)):
            raise ValueError("Query contains NaN or Inf values")

        probe_count = min(self.nprobe if nprobe is None else int(nprobe), self.effective_nlist)
        if probe_count <= 0:
            return []

        # Normalize query once for cosine (centroids/packed vectors are unit norm).
        search_query = query
        if self.metric == "cosine":
            q_norm = float(np.sqrt(np.dot(query, query)))
            search_query = (query / q_norm).astype(np.float32) if q_norm > 1e-12 else query

        # ---- Coarse search: score query against all centroids. ----
        centroid_scores = compute_scores(search_query, self.centroids, self.metric)
        higher_is_better = self.metric in ("cosine", "dot")
        probe_ids, _ = top_k_indices(centroid_scores, probe_count, higher_is_better)

        # ---- Fine search: score query only within probed clusters. ----
        candidate_slices = []
        for c in probe_ids:
            start = int(self.list_offsets[c])
            end = int(self.list_offsets[c + 1])
            if end > start:
                candidate_slices.append((start, end))

        if not candidate_slices:
            return []

        starts = np.array([s for s, _ in candidate_slices], dtype=np.int64)
        ends = np.array([e for _, e in candidate_slices], dtype=np.int64)
        lengths = ends - starts
        total_candidates = int(lengths.sum())

        cand_vectors = np.empty((total_candidates, self.dim), dtype=np.float32)
        cand_indices = np.empty(total_candidates, dtype=np.int32)
        offset = 0
        for s, e in candidate_slices:
            sl = slice(s, e)
            cand_vectors[offset : offset + (e - s)] = self.packed_vectors[sl]
            cand_indices[offset : offset + (e - s)] = self.packed_indices[sl]
            offset += e - s

        cand_scores = compute_scores(search_query, cand_vectors, self.metric)

        # The CSR partition assigns each vector to exactly one cluster and the
        # probed clusters are distinct, so ``cand_indices`` are already unique.
        # Defensively dedupe preserving first occurrence (a no-op here) so that
        # overlapping lists can never rank the same vector twice.  Empty
        # clusters were already skipped when building ``candidate_slices``.
        _, first_pos = np.unique(cand_indices, return_index=True)
        keep = np.sort(first_pos)
        cand_vectors = cand_vectors[keep]
        cand_indices = cand_indices[keep]
        cand_scores = cand_scores[keep]

        id_list = self.store.idx_to_id
        cand_ids = [id_list[int(packed_row)] for packed_row in cand_indices]

        # Deterministic Top-K with float32-aware tie-breaking (shared with BF).
        top_pos, top_vals = rank_top_k(
            cand_scores, cand_ids, k, higher_is_better, tolerance=6
        )

        results = []
        for j in range(len(top_pos)):
            results.append(
                SearchResult(id=cand_ids[int(top_pos[j])], score=float(top_vals[j]))
            )
        return results

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        if not self.is_built:
            raise RuntimeError("Cannot save an unbuilt IVF index. Call build() first.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        metadata = {
            "index_type": "ivf",
            "dim": self.dim,
            "metric": self.metric,
            "nlist": self.nlist,
            "effective_nlist": self.effective_nlist,
            "nprobe": self.nprobe,
            "ids": [str(vid) for vid in self.store.idx_to_id],
            "is_built": self.is_built,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        np.savez(
            path / "index_data.npz",
            centroids=self.centroids,
            packed_vectors=self.packed_vectors,
            packed_indices=self.packed_indices,
            list_offsets=self.list_offsets,
        )

    @classmethod
    def load(cls, path: str | Path) -> "IVFIndex":
        path = Path(path)
        with open(path / "metadata.json") as f:
            metadata = json.load(f)
        if metadata["index_type"] != "ivf":
            raise ValueError(f"Not an IVF index: {metadata['index_type']}")

        data = np.load(path / "index_data.npz")
        index = cls(
            dim=metadata["dim"],
            metric=metadata["metric"],
            nlist=metadata["nlist"],
            nprobe=metadata["nprobe"],
        )
        index.effective_nlist = metadata["effective_nlist"]
        index.centroids = data["centroids"].astype(np.float32)
        index.packed_vectors = data["packed_vectors"].astype(np.float32)
        index.packed_indices = data["packed_indices"].astype(np.int32)
        index.list_offsets = data["list_offsets"].astype(np.int64)
        index.is_built = True

        # Rebuild ID bookkeeping (raw vectors intentionally not re-stored).
        ids = metadata["ids"]
        index.store.idx_to_id = [ids[i] for i in range(len(ids))]  # preserve given types as str
        index.store.id_to_idx = {vid: i for i, vid in enumerate(index.store.idx_to_id)}
        index.store.vectors = np.empty((0, index.dim), dtype=np.float32)
        return index

    # ------------------------------------------------------------------ #
    # Memory / misc
    # ------------------------------------------------------------------ #
    def memory_usage_bytes(self) -> int:
        total = 0
        for attr in ("centroids", "packed_vectors", "packed_indices", "list_offsets"):
            arr = getattr(self, attr, None)
            if arr is not None:
                total += int(arr.nbytes)
        # ID bookkeeping overhead (raw vectors already freed after build).
        total += self.store.memory_usage_bytes()
        return int(total)

    def __len__(self) -> int:
        if self.packed_vectors is not None:
            return int(self.packed_vectors.shape[0])
        return len(self.store)
