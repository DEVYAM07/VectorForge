"""Tests for web/utils.py (parsing/validation/inspection) + CLI benchmark path."""

from __future__ import annotations

import argparse
import json
import runpy
import tempfile
from pathlib import Path

import numpy as np
import pytest

from vectorforge.bruteforce import BruteForceIndex
from vectorforge.ivf import IVFIndex
from vectorforge.metrics import compute_scores, top_k_indices

import web.utils as U


# --------------------------------------------------------------------------- #
# parse_query_vector
# --------------------------------------------------------------------------- #
def test_parse_query_vector_json():
    v = U.parse_query_vector("[0.1, -0.2, 0.3]", 3)
    assert v.dtype == np.float32
    assert v.shape == (3,)
    assert np.allclose(v, [0.1, -0.2, 0.3])


def test_parse_query_vector_comma_separated():
    v = U.parse_query_vector("0.1, -0.2, 0.3", 3)
    assert v.shape == (3,)
    assert v.dtype == np.float32


def test_parse_query_vector_dimension_mismatch():
    with pytest.raises(ValueError, match="Dimension mismatch"):
        U.parse_query_vector("[0.1, 0.2]", 3)


def test_parse_query_vector_empty_raises():
    with pytest.raises(ValueError, match="Empty"):
        U.parse_query_vector("", 3)


def test_parse_query_vector_nan_raises():
    # comma-separated NaN reaches the finiteness guard.
    with pytest.raises(ValueError, match="NaN or Inf"):
        U.parse_query_vector("0.1, nan", 2)
    # malformed / strict-JSON input still raises a ValueError.
    with pytest.raises(ValueError):
        U.parse_query_vector("[0.1, nan]", 2)


# --------------------------------------------------------------------------- #
# load_vectors
# --------------------------------------------------------------------------- #
def _write_tmp(suffix, data=None, text=None):
    path = Path(tempfile.mkdtemp()) / f"x{suffix}"
    if text is not None:
        path.write_text(text)
    elif data is not None:
        np.save(path, data) if suffix == ".npy" else None
    return path


def test_load_vectors_npy():
    arr = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "v.npy"
        np.save(p, arr)
        out = U.load_vectors(p)
    assert out.shape == (5, 4)
    assert out.dtype == np.float32


def test_load_vectors_csv():
    arr = np.random.default_rng(1).normal(size=(3, 2)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "v.csv"
        np.savetxt(p, arr, delimiter=",")
        out = U.load_vectors(p)
    assert out.shape == (3, 2)
    assert out.dtype == np.float32


def test_load_vectors_npz():
    arr = np.random.default_rng(2).normal(size=(4, 3)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "v.npz"
        np.savez(p, vectors=arr)
        out = U.load_vectors(p)
    assert out.shape == (4, 3)


def test_load_vectors_json():
    arr = [[0.1, 0.2], [0.3, 0.4]]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "v.json"
        p.write_text(json.dumps(arr))
        out = U.load_vectors(p)
    assert out.shape == (2, 2)


# --------------------------------------------------------------------------- #
# load_texts / load_ids
# --------------------------------------------------------------------------- #
def test_load_texts_txt():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.txt"
        p.write_text("doc one\n\ndoc two\ndoc three\n")
        texts = U.load_texts(p)
    assert texts == ["doc one", "doc two", "doc three"]


def test_load_texts_json_strings():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.json"
        p.write_text(json.dumps(["a", "b"]))
        assert U.load_texts(p) == ["a", "b"]


def test_load_texts_json_objects():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.json"
        p.write_text(json.dumps([{"title": "T", "text": "body"}, {"text": "only"}]))
        texts = U.load_texts(p)
    assert texts == ["T. body", "only"]


def test_load_ids_generated():
    assert U.load_ids(None, 4) == ["id_0", "id_1", "id_2", "id_3"]


def test_load_ids_file_mismatch_raises():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ids.json"
        p.write_text(json.dumps(["a", "b"]))
        with pytest.raises(ValueError, match="entries, expected 3"):
            U.load_ids(p, 3)


# --------------------------------------------------------------------------- #
# recall_at_k
# --------------------------------------------------------------------------- #
def test_recall_at_k_identical():
    assert U.recall_at_k(["a", "b", "c"], ["a", "b", "c"], 3) == 1.0


def test_recall_at_k_disjoint():
    assert U.recall_at_k(["a", "b"], ["c", "d"], 2) == 0.0


def test_recall_at_k_partial():
    assert U.recall_at_k(["a", "b", "x"], ["a", "y", "b"], 3) == 2 / 3


# --------------------------------------------------------------------------- #
# IVF probe inspection
# --------------------------------------------------------------------------- #
def _build_small_ivf(n=60, dim=8, nlist=6, seed=3):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(nlist, dim)).astype(np.float32) * 5.0
    points, ids = [], []
    per = n // nlist
    for c in range(nlist):
        pts = rng.normal(loc=centers[c], scale=0.3, size=(per, dim)).astype(np.float32)
        points.append(pts)
        for i in range(per):
            ids.append(f"p_{c}_{i}")
    X = np.vstack(points)
    ivf = IVFIndex(dim=dim, metric="cosine", nlist=nlist, nprobe=3, random_state=seed)
    ivf.add_batch(ids, X)
    ivf.build()
    return ivf, X, ids


def test_ivf_probe_inspection_counts_match_scanned():
    ivf, _, _ = _build_small_ivf()
    nprobe = 2
    info = U.inspect_ivf_probe(ivf, np.random.default_rng(0).normal(size=ivf.dim).astype(np.float32), nprobe)
    assert info["probe_count"] == nprobe
    assert info["effective_nlist"] == ivf.effective_nlist
    assert len(info["probed_centroids"]) == nprobe

    # Recompute the engine's coarse probe selection independently.
    q = np.random.default_rng(0).normal(size=ivf.dim).astype(np.float32)
    sq = q / float(np.sqrt(np.dot(q, q)))
    cent_scores = compute_scores(sq, ivf.centroids, ivf.metric)
    hib = ivf.metric in ("cosine", "dot")
    probe_ids, _ = top_k_indices(cent_scores, nprobe, hib)
    expected_scanned = sum(
        int(ivf.list_offsets[int(c) + 1] - ivf.list_offsets[int(c)])
        for c in probe_ids.tolist()
    )
    assert info["total_candidates_scanned"] == expected_scanned
    assert info["percent_scanned"] == 100.0 * expected_scanned / len(ivf)
    assert {c["centroid_id"] for c in info["probed_centroids"]} == set(probe_ids.tolist())


def test_ivf_probe_inspection_clamped_to_nlist():
    ivf, _, _ = _build_small_ivf(nlist=4)
    info = U.inspect_ivf_probe(ivf, np.zeros(ivf.dim, dtype=np.float32), nprobe=100)
    assert info["probe_count"] == ivf.effective_nlist


# --------------------------------------------------------------------------- #
# sentence-transformers availability (no model downloaded / network used)
# --------------------------------------------------------------------------- #
def test_sentence_transformers_available_returns_bool():
    available, exc = U.sentence_transformers_available()
    assert isinstance(available, bool)
    if not available:
        assert exc is not None


# --------------------------------------------------------------------------- #
# CLI benchmark path resolution
# --------------------------------------------------------------------------- #
def test_cli_benchmark_path_resolves_to_real_script(monkeypatch):
    from vectorforge import cli

    called = {}

    def fake_run_path(path, run_name=None):
        called["path"] = path

    monkeypatch.setattr(runpy, "run_path", fake_run_path)
    rc = cli.cmd_benchmark(argparse.Namespace())
    assert rc == 0
    assert "path" in called
    resolved = Path(called["path"])
    assert resolved.name == "run_benchmarks.py"
    assert resolved.exists()
    assert str(resolved).endswith("benchmarks/run_benchmarks.py")


# --------------------------------------------------------------------------- #
# Dataset fingerprint / index-pair synchronization (Tab 1 bug fix)
# --------------------------------------------------------------------------- #
def _small_texts(n=6):
    return [f"document number {i} about topic {i % 3}" for i in range(n)]


def test_dataset_fingerprint_stable_for_identical_input():
    ids = [f"id_{i}" for i in range(4)]
    texts = _small_texts(4)
    fp1 = U.dataset_fingerprint("Built-in 90 Research Papers", "cosine", 10, ids, texts)
    fp2 = U.dataset_fingerprint("Built-in 90 Research Papers", "cosine", 10, ids, texts)
    assert fp1 == fp2
    assert len(fp1) == 16


def test_dataset_fingerprint_changes_on_source():
    ids = [f"id_{i}" for i in range(4)]
    texts = _small_texts(4)
    fp_builtin = U.dataset_fingerprint("Built-in 90 Research Papers", "cosine", 10, ids, texts)
    fp_custom = U.dataset_fingerprint("Custom User Documents", "cosine", 10, ids, texts)
    assert fp_builtin != fp_custom


def test_dataset_fingerprint_changes_on_metric_nlist_content():
    ids = [f"id_{i}" for i in range(4)]
    texts = _small_texts(4)
    base = U.dataset_fingerprint("Built-in 90 Research Papers", "cosine", 10, ids, texts)
    assert base != U.dataset_fingerprint("Built-in 90 Research Papers", "euclidean", 10, ids, texts)
    assert base != U.dataset_fingerprint("Built-in 90 Research Papers", "cosine", 4, ids, texts)
    assert base != U.dataset_fingerprint("Built-in 90 Research Papers", "cosine", 10, ids, _small_texts(5))


def test_clamp_nlist_bounds():
    assert U.clamp_nlist(100, 10) == 10   # clamped down to corpus size
    assert U.clamp_nlist(0, 50) == 1      # clamped up to >= 1
    assert U.clamp_nlist(-5, 50) == 1
    assert U.clamp_nlist(7, 50) == 7      # unchanged when in range


def test_validate_index_pair_in_sync():
    rng = np.random.default_rng(0)
    ids = [f"v_{i}" for i in range(20)]
    X = rng.normal(size=(20, 8)).astype(np.float32)
    ivf = IVFIndex(dim=8, metric="cosine", nlist=4, nprobe=2, random_state=42)
    ivf.add_batch(ids, X)
    ivf.build()
    bf = BruteForceIndex(dim=8, metric="cosine")
    bf.add_batch(ids, X)
    bf.build()
    ok, msg = U.validate_index_pair(ivf, bf)
    assert ok is True, msg


def test_validate_index_pair_mismatched_n():
    rng = np.random.default_rng(0)
    ids = [f"v_{i}" for i in range(20)]
    X = rng.normal(size=(20, 8)).astype(np.float32)
    ivf = IVFIndex(dim=8, metric="cosine", nlist=4, nprobe=2, random_state=42)
    ivf.add_batch(ids, X)
    ivf.build()
    bf = BruteForceIndex(dim=8, metric="cosine")
    bf.add_batch(ids[:5], X[:5])
    bf.build()
    ok, msg = U.validate_index_pair(ivf, bf)
    assert ok is False
    assert "out of sync" in msg


def test_validate_index_pair_mismatched_ids():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 8)).astype(np.float32)
    ivf = IVFIndex(dim=8, metric="cosine", nlist=4, nprobe=2, random_state=42)
    ivf.add_batch([f"a_{i}" for i in range(20)], X)
    ivf.build()
    bf = BruteForceIndex(dim=8, metric="cosine")
    bf.add_batch([f"b_{i}" for i in range(20)], X)
    bf.build()
    ok, msg = U.validate_index_pair(ivf, bf)
    assert ok is False
    assert "differ" in msg


def test_build_semantic_index_pair_in_sync():
    """IVF and BF built from the same corpus stay in sync (ids + counts)."""
    available, _ = U.sentence_transformers_available()
    if not available:
        pytest.skip("sentence-transformers not installed")
    texts = _small_texts(12)
    ids = [f"doc_{i}" for i in range(12)]
    ivf, bf, embeddings = U.build_semantic_index_pair(
        texts, ids, nlist=4, metric="cosine", source="Custom User Documents")
    assert embeddings.dtype == np.float32
    assert embeddings.shape == (12, 384)
    ok, msg = U.validate_index_pair(ivf, bf)
    assert ok is True, msg
    assert int(len(ivf)) == 12
    assert int(len(bf)) == 12
    # effective_nlist clamped to corpus size
    assert ivf.effective_nlist == 4

