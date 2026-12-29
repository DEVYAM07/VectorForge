"""Base interface shared by all VectorForge indexes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .metrics import MetricType


@dataclass(frozen=True)
class SearchResult:
    """A single nearest-neighbor search result."""

    id: str | int
    score: float


class BaseIndex(ABC):
    """Abstract base class for every VectorForge index."""

    def __init__(self, dim: int, metric: MetricType = "cosine") -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        self.dim = int(dim)
        self.metric = metric
        self.is_built = False

    @abstractmethod
    def add(self, vector_id: str | int, vector) -> None:  # noqa: ANN001
        ...

    @abstractmethod
    def add_batch(self, vector_ids, vectors) -> None:  # noqa: ANN001
        ...

    @abstractmethod
    def build(self) -> None:
        ...

    @abstractmethod
    def search(self, query, k: int = 10, **kwargs) -> list[SearchResult]:  # noqa: ANN001
        ...

    @abstractmethod
    def save(self, path: str | Path) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseIndex":
        ...

    @abstractmethod
    def memory_usage_bytes(self) -> int:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...
