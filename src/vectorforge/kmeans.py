"""K-Means clustering from scratch (NumPy only).

Lloyd's algorithm with chunked assignment to avoid ever allocating the
(N, n_clusters, D) 3D broadcasting tensor (which would exceed ~13 GB at
N=100k, C=256, D=128). Supports Euclidean, Cosine (spherical), and Dot metrics.

No sklearn, scipy, faiss, or similar libraries are used.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .metrics import MetricType, cosine_similarity, normalize_vectors

InitMethod = Literal["kmeans++", "random"]


class KMeans:
    """From-scratch K-Means (Lloyd's algorithm) with chunked assignment.

    Parameters
    ----------
    n_clusters:
        Number of clusters (centroids).
    metric:
        Distance/similarity used for assignment. ``"cosine"`` runs spherical
        K-Means (data and centroids are L2-normalized; assignment maximizes
        cosine similarity). ``"dot"`` is treated as spherical K-Means on
        normalized vectors so centroid magnitudes stay bounded.
    max_iters:
        Maximum number of Lloyd iterations.
    tol:
        Convergence threshold on the max L2 centroid shift per iteration.
    init:
        ``"kmeans++"`` (smart seeding) or ``"random"`` (uniform pick).
    chunk_size:
        Number of rows processed per assignment chunk (bounds peak memory).
    random_state:
        Seed for reproducibility (None = non-deterministic).
    """

    def __init__(
        self,
        n_clusters: int,
        metric: MetricType = "euclidean",
        max_iters: int = 25,
        tol: float = 1e-4,
        init: InitMethod = "kmeans++",
        chunk_size: int = 10000,
        random_state: int | None = 42,
    ) -> None:
        if n_clusters <= 0:
            raise ValueError("n_clusters must be a positive integer")
        self.n_clusters = int(n_clusters)
        self.metric = metric
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.init = init
        self.chunk_size = int(chunk_size)
        self.random_state = random_state

        # Fitted outputs.
        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.n_iter_: int = 0
        self.inertia_: float = 0.0

    # ------------------------------------------------------------------ #
    # Distance helpers (chunk-safe, 2D only)
    # ------------------------------------------------------------------ #
    def _assign_chunk(self, chunk: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Assign rows of ``chunk`` to the nearest centroid.

        Returns an int32 array of shape (chunk_rows,) with cluster ids.
        Never materializes a 3D (chunk, n_clusters, D) tensor.
        """
        if self.metric == "cosine" or self.metric == "dot":
            # Spherical K-Means: maximize cosine similarity == minimize
            # Euclidean distance on normalized vectors (centroids are unit norm).
            sims = chunk @ centroids.T  # (chunk, n_clusters)
            return np.argmax(sims, axis=1).astype(np.int32)

        # Euclidean: ||x - c||^2 = ||x||^2 + ||c||^2 - 2(x.c)
        chunk_sq = np.sum(chunk * chunk, axis=1, keepdims=True)  # (chunk, 1)
        cent_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T  # (1, C)
        dist_sq = chunk_sq + cent_sq - 2.0 * (chunk @ centroids.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        return np.argmin(dist_sq, axis=1).astype(np.int32)

    def _assign(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        labels = np.empty(n, dtype=np.int32)
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            labels[start:end] = self._assign_chunk(X[start:end], centroids)
        return labels

    # ------------------------------------------------------------------ #
    # Initialization
    # ------------------------------------------------------------------ #
    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        idx = rng.choice(n, size=self.n_clusters, replace=False)
        return X[idx].astype(np.float32, copy=True)

    def _init_kmeans_pp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """K-Means++ seeding with chunked squared-distance computation."""
        n = X.shape[0]
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=np.float32)
        # First centroid: uniform random pick.
        first = rng.integers(0, n)
        centroids[0] = X[first]

        # Squared distance of each point to the nearest chosen centroid so far.
        dist_sq = np.full(n, np.inf, dtype=np.float64)

        for c in range(1, self.n_clusters):
            # Update dist_sq with distances to the newest centroid (chunked).
            cent = centroids[c - 1 : c]  # (1, D)
            for start in range(0, n, self.chunk_size):
                end = min(start + self.chunk_size, n)
                chunk = X[start:end]
                diff = chunk - cent
                d2 = np.sum(diff * diff, axis=1)
                dist_sq[start:end] = np.minimum(dist_sq[start:end], d2)

            # Sample next centroid with probability proportional to D(x)^2.
            total = float(dist_sq.sum())
            if not np.isfinite(total) or total <= 0.0:
                # Degenerate: all points already coincide with centroids.
                centroids[c] = X[rng.integers(0, n)]
                continue
            probs = dist_sq / total
            cum = np.cumsum(probs)
            r = rng.random()
            idx = int(np.searchsorted(cum, r))
            idx = min(max(idx, 0), n - 1)
            centroids[c] = X[idx]

        return centroids

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        n, d = X.shape
        if n == 0:
            raise ValueError("Cannot fit K-Means on empty data")
        self.n_clusters = min(self.n_clusters, n)

        rng = np.random.default_rng(self.random_state)

        # Spherical K-Means works on L2-normalized data.
        if self.metric in ("cosine", "dot"):
            X_work = normalize_vectors(X)
        else:
            X_work = X

        # Initialize centroids.
        if self.init == "kmeans++":
            centroids = self._init_kmeans_pp(X_work, rng)
        elif self.init == "random":
            centroids = self._init_random(X_work, rng)
        else:
            raise ValueError(f"Unknown init method: {self.init!r}")

        if self.metric in ("cosine", "dot"):
            centroids = normalize_vectors(centroids)

        labels = np.empty(n, dtype=np.int32)
        self.n_iter_ = 0

        for it in range(self.max_iters):
            old_centroids = centroids.copy()
            labels = self._assign(X_work, centroids)

            # Recompute centroids as the mean of assigned points.
            new_centroids = np.zeros_like(centroids)
            counts = np.zeros(self.n_clusters, dtype=np.float64)
            np.add.at(counts, labels, 1.0)
            np.add.at(new_centroids, labels, X_work)

            # Handle empty clusters: re-seed from a random data point.
            empty = counts == 0
            if np.any(empty):
                for c in np.nonzero(empty)[0]:
                    centroids[c] = X_work[rng.integers(0, n)]
                # Add the re-seeded points into the mean accumulation so they
                # are reflected; simpler: just place re-seed directly below.
                new_centroids[empty] = centroids[empty]
                counts[empty] = 1.0

            nonzero = counts > 0
            new_centroids[nonzero] = new_centroids[nonzero] / counts[nonzero, None]

            centroids = new_centroids
            if self.metric in ("cosine", "dot"):
                centroids = normalize_vectors(centroids)

            self.n_iter_ = it + 1

            # Convergence: max L2 shift of centroids.
            shift = float(np.max(np.linalg.norm(centroids - old_centroids, axis=1)))
            if shift < self.tol:
                break

        # Final assignment and inertia.
        labels = self._assign(X_work, centroids)
        self.centroids_ = centroids.astype(np.float32, copy=False)
        self.labels_ = labels.astype(np.int32, copy=False)

        # Inertia: sum of squared distance to assigned centroid.
        assigned = self.centroids_[self.labels_]
        diff = X_work - assigned
        self.inertia_ = float(np.sum(diff * diff))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("KMeans has not been fitted yet. Call fit() first.")
        X = np.asarray(X, dtype=np.float32)
        if self.metric in ("cosine", "dot"):
            X = normalize_vectors(X)
        return self._assign(X, self.centroids_)
