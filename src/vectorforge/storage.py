"""FR1, FR6 - VectorStore: raw float32 array store with unique external IDs."""

from __future__ import annotations

from typing import Iterable, Sequence, Union

import numpy as np

# A vector ID may be a str or an int; we preserve the type given by the caller.
VectorID = Union[str, int]


class VectorStore:
    """In-memory store of float32 vectors keyed by unique external IDs.

    Attributes
    ----------
    dim:
        Dimensionality of every stored vector.
    vectors:
        Contiguous float32 array of shape (N, D).
    id_to_idx:
        Mapping from external ID -> row index in ``vectors``.
    idx_to_id:
        List where index -> external ID (mirrors rows of ``vectors``).
    """

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        self.dim = int(dim)
        self.vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self.id_to_idx: dict[VectorID, int] = {}
        self.idx_to_id: list[VectorID] = []

    # ------------------------------------------------------------------ #
    # Validation helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_vector(vector: np.ndarray, dim: int) -> np.ndarray:
        """Cast to contiguous float32, check dim / NaN / Inf."""
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != dim:
            raise ValueError(
                f"Vector dimension mismatch: expected {dim}, got {arr.shape[1]}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Vector contains NaN or Inf values")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _check_unique(self, vector_ids: Iterable[VectorID]) -> None:
        """Raise ValueError if any ID already exists (in store or batch)."""
        seen: set[VectorID] = set()
        for vid in vector_ids:
            if vid in self.id_to_idx:
                raise ValueError(f"Duplicate ID: {vid!r} already exists in store")
            if vid in seen:
                raise ValueError(f"Duplicate ID within batch: {vid!r}")
            seen.add(vid)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add(self, vector_id: VectorID, vector: np.ndarray) -> None:
        """Insert a single (id, vector) pair."""
        arr = self._validate_vector(vector, self.dim)
        self._check_unique([vector_id])

        new_row = arr.astype(np.float32, copy=False)
        self.vectors = np.concatenate([self.vectors, new_row], axis=0)
        idx = len(self.idx_to_id)
        self.id_to_idx[vector_id] = idx
        self.idx_to_id.append(vector_id)

    def add_batch(self, vector_ids: Sequence[VectorID], vectors: np.ndarray) -> None:
        """Bulk-insert many (id, vector) pairs efficiently."""
        vector_ids = list(vector_ids)
        arr = self._validate_vector(vectors, self.dim)
        if arr.shape[0] != len(vector_ids):
            raise ValueError(
                f"ID count ({len(vector_ids)}) does not match vector count "
                f"({arr.shape[0]})"
            )
        self._check_unique(vector_ids)

        start = len(self.idx_to_id)
        self.vectors = np.concatenate([self.vectors, arr], axis=0)
        for offset, vid in enumerate(vector_ids):
            idx = start + offset
            self.id_to_idx[vid] = idx
            self.idx_to_id.append(vid)

    def get_vector(self, vector_id: VectorID) -> np.ndarray:
        """Return a copy of the stored vector for the given ID."""
        if vector_id not in self.id_to_idx:
            raise KeyError(f"ID not found: {vector_id!r}")
        return self.vectors[self.id_to_idx[vector_id]].copy()

    def __len__(self) -> int:
        return len(self.idx_to_id)

    def memory_usage_bytes(self) -> int:
        """Exact bytes for the stored vector array (unique copy, counted once).

        ID bookkeeping (dict/list/strings) is Python object overhead, not a
        duplicated vector array, and is intentionally excluded so that
        ``memory_usage_bytes`` reflects the actual numeric storage and never
        double-counts the raw store alongside packed/index arrays.
        """
        return int(self.vectors.nbytes)
