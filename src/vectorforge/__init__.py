"""VectorForge - a from-scratch vector search engine (Python + NumPy)."""

from .base import BaseIndex, SearchResult
from .bruteforce import BruteForceIndex
from .ivf import IVFIndex
from .kmeans import KMeans
from .metrics import (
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
from .storage import VectorStore

__all__ = [
    "BaseIndex",
    "BruteForceIndex",
    "IVFIndex",
    "KMeans",
    "SearchResult",
    "VectorStore",
    "MetricType",
    "cosine_similarity",
    "compute_scores",
    "dot_product",
    "euclidean_distance",
    "normalize_vectors",
    "squared_euclidean_distance",
    "top_k_indices",
    "rank_top_k",
]

__version__ = "0.1.0"
