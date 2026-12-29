"""Tests for storage.py (FR1, FR6)."""

import numpy as np
import pytest

from vectorforge.storage import VectorStore


def test_add_single_and_get():
    store = VectorStore(dim=3)
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    store.add("a", v)
    assert len(store) == 1
    assert store.dim == 3
    got = store.get_vector("a")
    assert got.dtype == np.float32
    assert np.allclose(got, v)
    # Not a live reference (copy).
    got[0] = 999.0
    assert store.get_vector("a")[0] == 1.0


def test_add_batch():
    store = VectorStore(dim=2)
    ids = ["a", "b", "c"]
    vecs = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    store.add_batch(ids, vecs)
    assert len(store) == 3
    for i, vid in enumerate(ids):
        assert np.allclose(store.get_vector(vid), vecs[i])


def test_dimension_mismatch():
    store = VectorStore(dim=3)
    with pytest.raises(ValueError):
        store.add("a", np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError):
        store.add_batch(["a"], np.zeros((1, 2), dtype=np.float32))


def test_nan_inf_rejected():
    store = VectorStore(dim=2)
    with pytest.raises(ValueError):
        store.add("a", np.array([np.nan, 1.0], dtype=np.float32))
    with pytest.raises(ValueError):
        store.add("a", np.array([np.inf, 1.0], dtype=np.float32))


def test_duplicate_id_single():
    store = VectorStore(dim=2)
    store.add("a", np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError):
        store.add("a", np.ones(2, dtype=np.float32))


def test_duplicate_id_batch_internal():
    store = VectorStore(dim=2)
    with pytest.raises(ValueError):
        store.add_batch(["a", "a"], np.zeros((2, 2), dtype=np.float32))


def test_duplicate_id_batch_against_store():
    store = VectorStore(dim=2)
    store.add("a", np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError):
        store.add_batch(["b", "a"], np.zeros((2, 2), dtype=np.float32))


def test_cast_to_float32():
    store = VectorStore(dim=2)
    store.add("a", np.array([1.5, 2.5], dtype=np.float64))
    assert store.vectors.dtype == np.float32
    assert store.vectors.flags["C_CONTIGUOUS"]


def test_int_ids():
    store = VectorStore(dim=2)
    store.add(1, np.zeros(2, dtype=np.float32))
    store.add(2, np.ones(2, dtype=np.float32))
    assert len(store) == 2
    assert store.get_vector(1)[0] == 0.0


def test_get_missing_key():
    store = VectorStore(dim=2)
    with pytest.raises(KeyError):
        store.get_vector("missing")


def test_memory_usage_positive():
    store = VectorStore(dim=4)
    store.add_batch(["a", "b"], np.ones((2, 4), dtype=np.float32))
    assert store.memory_usage_bytes() > 0
