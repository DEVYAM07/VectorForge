"""Reproducible synthetic clustered datasets for benchmarks.

Generates Gaussian-mixture data whose nearest-neighbor structure mirrors real
embeddings (tight clusters), rather than pure uniform noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RNG_SEED = 42


@dataclass
class Dataset:
    name: str
    base: np.ndarray      # (N, D) float32
    queries: np.ndarray   # (Q, D) float32
    n: int
    dim: int


def generate_clustered_dataset(
    n: int,
    dim: int = 128,
    n_queries: int = 200,
    n_centers: int | None = None,
    spread: float = 1.5,
    noise: float = 1.0,
    seed: int = RNG_SEED,
) -> Dataset:
    """Generate a clustered Gaussian-mixture dataset.

    Parameters
    ----------
    n:
        Number of base vectors.
    dim:
        Dimensionality.
    n_queries:
        Number of query vectors drawn from the same mixture.
    n_centers:
        Number of cluster centers (defaults to max(10, n // 200)).
    spread:
        Per-cluster isotropic std of the Gaussian around each center.
    noise:
        Extra isotropic Gaussian std added to every base and query vector so
        clusters genuinely overlap (higher = more overlap / harder retrieval).
    seed:
        RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    if n_centers is None:
        n_centers = max(10, min(200, n // 200))
    n_centers = min(n_centers, n)

    # Random cluster centers on a hypersphere-like cloud.
    centers = rng.normal(size=(n_centers, dim)).astype(np.float32)
    # Scale centers apart so clusters are separable.
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * (
        np.sqrt(dim) * 2.0
    )

    base = np.empty((n, dim), dtype=np.float32)
    base_labels = rng.integers(0, n_centers, size=n)
    for c in range(n_centers):
        mask = base_labels == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        base[mask] = rng.normal(loc=centers[c], scale=spread, size=(cnt, dim)).astype(np.float32)

    # Slight isotropic noise so clusters genuinely overlap in 128D.
    if noise > 0:
        base = base + rng.normal(scale=noise, size=(n, dim)).astype(np.float32)

    # Queries from the same mixture.
    queries = np.empty((n_queries, dim), dtype=np.float32)
    query_labels = rng.integers(0, n_centers, size=n_queries)
    for c in range(n_centers):
        mask = query_labels == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        queries[mask] = rng.normal(loc=centers[c], scale=spread, size=(cnt, dim)).astype(np.float32)

    if noise > 0:
        queries = queries + rng.normal(scale=noise, size=(n_queries, dim)).astype(np.float32)

    return Dataset(
        name=f"{n}@{dim}",
        base=base,
        queries=queries,
        n=n,
        dim=dim,
    )


def standard_sizes() -> list[Dataset]:
    """The canonical benchmark sizes: 1K, 10K, 100K @ 128D.

    100K uses a wider spread + isotropic noise so clusters overlap and the
    Recall@10 vs. nprobe curve is informative (not flat at 1.0).
    """
    return [
        generate_clustered_dataset(1_000, dim=128, n_centers=50, spread=1.0, noise=0.5),
        generate_clustered_dataset(10_000, dim=128, n_centers=200, spread=1.5, noise=0.75),
        generate_clustered_dataset(100_000, dim=128, n_centers=200, spread=3.5, noise=2.0),
    ]
