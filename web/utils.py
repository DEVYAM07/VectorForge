"""Shared helpers for VectorForge Studio (web/).

Safe vector/file loaders, a cached SentenceTransformer loader, IVF probe
inspection, recall@K computation, and index persistence helpers.

This module belongs to the optional ``web`` extra and may import Streamlit,
Plotly, and Pandas. The core engine under ``src/vectorforge/`` remains
stdlib + NumPy only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import streamlit as st

from vectorforge.bruteforce import BruteForceIndex
from vectorforge.ivf import IVFIndex
from vectorforge.metrics import MetricType, compute_scores, top_k_indices

SENTENCE_TRANSFORMERS_MODEL = "all-MiniLM-L6-v2"
SENTENCE_DIM = 384


# --------------------------------------------------------------------------- #
# Optional dependency: sentence-transformers
# --------------------------------------------------------------------------- #
def sentence_transformers_available() -> tuple[bool, BaseException | None]:
    """Return (available, exception) for ``sentence-transformers``."""
    try:
        import sentence_transformers  # noqa: F401
        return True, None
    except ImportError as exc:  # pragma: no cover - depends on env
        return False, exc


@st.cache_resource(show_spinner="Loading all-MiniLM-L6-v2 embedding model...")
def _load_sentence_transformer(model_name: str = SENTENCE_TRANSFORMERS_MODEL):
    """Cache the SentenceTransformer model across reruns (resource cache)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def encode_texts(texts: list[str], model_name: str = SENTENCE_TRANSFORMERS_MODEL) -> np.ndarray:
    """Encode a list of texts into float32 embeddings (normalized)."""
    available, exc = sentence_transformers_available()
    if not available:
        raise RuntimeError(
            "sentence-transformers is not installed. Install the web extra: "
            "pip install -e \".[web]\"  (or pip install sentence-transformers)"
        ) from exc
    model = _load_sentence_transformer(model_name)
    embeddings = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(embeddings, dtype=np.float32)


# --------------------------------------------------------------------------- #
# File / vector loaders
# --------------------------------------------------------------------------- #
def load_vectors(path: str | Path) -> np.ndarray:
    """Load a (N, D) float32 vector array from .npy / .npz / .csv / .json."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    suffix = p.suffix.lower()

    if suffix == ".npy":
        arr = np.load(p)
    elif suffix == ".npz":
        with np.load(p) as z:
            arr = z[z.files[0]]
    elif suffix == ".csv":
        import pandas as pd

        df = pd.read_csv(p, header=None)
        arr = df.to_numpy(dtype=np.float32)
    elif suffix == ".json":
        data = json.loads(p.read_text())
        arr = np.array(data, dtype=np.float32)
    else:
        raise ValueError(
            f"Unsupported vector file type: {suffix} (expected .npy, .npz, .csv, .json)"
        )

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D (N, D) array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector file contains NaN or Inf values")
    return arr


def load_ids(path: str | Path | None, n: int) -> list[str]:
    """Load N IDs from a JSON file, or generate ``id_0..id_{N-1}`` defaults."""
    if path is None:
        return [f"id_{i}" for i in range(n)]
    p = Path(path)
    data = json.loads(p.read_text())
    if isinstance(data, dict):
        ids = data.get("ids", [])
    else:
        ids = data
    ids = [str(v) for v in ids]
    if len(ids) != n:
        raise ValueError(f"IDs file has {len(ids)} entries, expected {n}")
    return ids


def load_texts(path: str | Path) -> list[str]:
    """Load documents from .txt / .csv / .json.

    - .txt: one document per non-empty line.
    - .csv: picks the best text column (named text/document/abstract, else the
      largest string column).
    - .json: list of strings, or list of objects with a ``text``/``abstract``
      field (title prepended when present), or a dict with a ``texts`` key.
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".txt":
        return [line.strip() for line in p.read_text().splitlines() if line.strip()]

    if suffix == ".json":
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            data = data.get("texts", [])
        texts = []
        for item in data:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("abstract") or item.get("body", "")
                title = item.get("title") or item.get("heading", "")
                texts.append(f"{title}. {text}".strip() if title else str(text))
            else:
                texts.append(str(item))
        return [t for t in texts if t]

    if suffix == ".csv":
        import pandas as pd

        df = pd.read_csv(p)
        text_cols = [c for c in df.columns if str(c).lower() in
                     {"text", "document", "abstract", "body", "content"}]
        if text_cols:
            col = text_cols[0]
        else:
            # Pick the column with the longest average string length.
            best_col, best_len = None, -1
            for c in df.columns:
                series = df[c].dropna().astype(str)
                if len(series) == 0:
                    continue
                avg = series.str.len().mean()
                if avg > best_len:
                    best_len, best_col = avg, c
            col = best_col
        if col is None:
            raise ValueError("No usable text column found in CSV.")
        return [str(t) for t in df[col].dropna().tolist()]

    raise ValueError(
        f"Unsupported text file type: {suffix} (expected .txt, .csv, .json)"
    )


def parse_query_vector(text: str, dim: int) -> np.ndarray:
    """Parse a query vector from JSON or comma-separated text, validated to ``dim``."""
    text = text.strip()
    if not text:
        raise ValueError("Empty query vector.")
    try:
        data = json.loads(text)
        arr = np.array(data, dtype=np.float32)
    except (json.JSONDecodeError, ValueError):
        parts = [p.strip() for p in text.split(",") if p.strip()]
        arr = np.array([float(p) for p in parts], dtype=np.float32)

    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.shape[0] != dim:
        raise ValueError(
            f"Dimension mismatch: expected {dim}, got {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Query vector contains NaN or Inf values.")
    return arr


# --------------------------------------------------------------------------- #
# Metrics helpers
# --------------------------------------------------------------------------- #
def recall_at_k(retrieved_ids: list, ground_truth_ids: list, k: int) -> float:
    """Recall@K = |retrieved[:K] intersect ground_truth[:K]| / K."""
    k = max(1, int(k))
    gt = set(ground_truth_ids[:k])
    ret = set(retrieved_ids[:k])
    return len(gt & ret) / float(k)


def higher_is_better(metric: MetricType) -> bool:
    return metric in ("cosine", "dot")


# --------------------------------------------------------------------------- #
# IVF probe inspection (read-only, mirrors engine math without modifying it)
# --------------------------------------------------------------------------- #
def inspect_ivf_probe(index: IVFIndex, query: np.ndarray, nprobe: int) -> dict[str, Any]:
    """Report which centroids IVF would probe and how many vectors it scans.

    Replicates the IVF coarse probing logic (centroid scoring + top-nprobe
    selection + CSR list lengths) purely for observability. Does not call
    ``index.search`` and does not modify any engine state.
    """
    if not index.is_built:
        raise RuntimeError("IVF index must be built before probe inspection.")
    query = np.asarray(query, dtype=np.float32)
    if query.shape[0] != index.dim:
        raise ValueError(
            f"Query dimension {query.shape[0]} != index dimension {index.dim}"
        )

    search_query = query
    if index.metric == "cosine":
        q_norm = float(np.sqrt(np.dot(query, query)))
        search_query = (query / q_norm).astype(np.float32) if q_norm > 1e-12 else query

    centroid_scores = compute_scores(search_query, index.centroids, index.metric)
    hib = higher_is_better(index.metric)
    probe_count = min(int(nprobe), index.effective_nlist)
    probe_ids, probe_scores = top_k_indices(centroid_scores, probe_count, hib)

    probed = []
    total_candidates = 0
    for cid, score in zip(probe_ids.tolist(), probe_scores.tolist()):
        c = int(cid)
        start = int(index.list_offsets[c])
        end = int(index.list_offsets[c + 1])
        count = max(0, end - start)
        total_candidates += count
        probed.append(
            {
                "centroid_id": c,
                "score": float(score),
                "vectors_in_list": count,
            }
        )

    return {
        "metric": index.metric,
        "effective_nlist": int(index.effective_nlist),
        "probe_count": int(probe_count),
        "query_norm": float(np.sqrt(np.dot(query, query))),
        "probed_centroids": probed,
        "total_candidates_scanned": int(total_candidates),
        "index_size": int(len(index)),
        "percent_scanned": (
            100.0 * total_candidates / int(len(index)) if len(index) else 0.0
        ),
    }


# --------------------------------------------------------------------------- #
# Index persistence helpers
# --------------------------------------------------------------------------- #
def load_saved_index(path: str | Path):
    """Load a saved BruteForce or IVF index directory via its metadata.json."""
    p = Path(path)
    meta_path = p / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Not a saved index directory (no metadata.json): {p}")
    with open(meta_path) as f:
        metadata = json.load(f)
    index_type = metadata.get("index_type")
    if index_type == "ivf":
        return IVFIndex.load(p)
    if index_type == "bruteforce":
        return BruteForceIndex.load(p)
    raise ValueError(f"Unknown index_type in metadata: {index_type!r}")


def index_summary(index) -> dict[str, Any]:
    """Compact summary dict for an index (type, dim, n, memory, metric)."""
    index_type = "ivf" if isinstance(index, IVFIndex) else "bruteforce"
    return {
        "index_type": index_type,
        "dim": int(index.dim),
        "metric": index.metric,
        "n": int(len(index)),
        "memory_mb": float(index.memory_usage_bytes() / 1e6),
        "is_built": bool(getattr(index, "is_built", False)),
        "effective_nlist": int(getattr(index, "effective_nlist", 0) or 0),
    }


def save_index_to_dir(index, dirname: str | Path) -> dict[str, Any]:
    """Persist an index to a directory and return a summary of saved files."""
    path = Path(dirname)
    path.mkdir(parents=True, exist_ok=True)
    index.save(path)
    files = sorted(f.name for f in path.iterdir())
    return {
        "path": str(path.resolve()),
        "files": files,
        "memory_mb": float(index.memory_usage_bytes() / 1e6),
        "n": int(len(index)),
        "dim": int(index.dim),
        "index_type": "ivf" if isinstance(index, IVFIndex) else "bruteforce",
    }


# --------------------------------------------------------------------------- #
# Dataset fingerprinting & index-pair synchronization (Tab 1 bug fix)
# --------------------------------------------------------------------------- #
def _content_hash(texts: list[str], ids: list[str]) -> str:
    """Stable content hash over (id, text) pairs used for cache invalidation."""
    payload = "\n".join(f"{i}\t{t}" for i, t in zip(ids, texts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def dataset_fingerprint(source: str, metric: str, nlist: int,
                        ids: list[str], texts: list[str]) -> str:
    """Fingerprint that changes whenever the indexed corpus or config changes.

    Covers source mode, metric, nlist, the ID list, and document content, so
    switching between Built-in and Custom documents (or re-uploading a file)
    always invalidates the cached index pair.
    """
    n = len(texts)
    payload = "|".join([
        source,
        metric,
        str(int(nlist)),
        str(n),
        _content_hash(texts, ids),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def clamp_nlist(nlist: int, n: int) -> int:
    """Clamp nlist to a safe, positive value not exceeding the corpus size."""
    nlist = max(1, int(nlist))
    return min(nlist, max(1, int(n)))


def validate_index_pair(ivf, bf) -> Tuple[bool, str]:
    """Validate that an IVF index and its Brute-Force ground truth are in sync.

    Returns ``(ok, message)``. When out of sync (different vector counts or
    non-matching ID sets) the caller should not compute Recall@K or missed
    boundary items, because they would compare two different corpora.
    """
    if ivf is None or bf is None:
        return False, "Index pair not built yet."
    n_ivf = int(len(ivf))
    n_bf = int(len(bf))
    if n_ivf != n_bf:
        return False, (
            f"Index out of sync: IVF has {n_ivf} vectors but Brute-Force has "
            f"{n_bf}. Rebuild the index.")
    ids_ivf = {str(v) for v in ivf.store.idx_to_id}
    ids_bf = {str(v) for v in bf.store.idx_to_id}
    if ids_ivf != ids_bf:
        only_ivf = sorted(ids_ivf - ids_bf)[:5]
        only_bf = sorted(ids_bf - ids_ivf)[:5]
        return False, (
            "Index ID sets differ: IVF-only "
            + ", ".join(only_ivf)
            + "; BF-only "
            + ", ".join(only_bf)
            + ". Rebuild the index.")
    return True, "Index pair in sync."


def _persisted_index_matches_corpus(saved_dir: Path, ids: list[str],
                                    dim: int, metric: str,
                                    nlist: int):
    """Load a saved IVF index only if it matches the active corpus exactly.

    Returns the IVF index or ``None`` when it should be rebuilt. Never returns
    a persisted index whose IDs/dim/metric differ from the active corpus, which
    was the root cause of Tab 1 comparing ``paper_*`` IVF IDs against
    ``doc_*`` Brute-Force IDs.
    """
    meta_path = saved_dir / "metadata.json"
    data_path = saved_dir / "index_data.npz"
    if not (meta_path.exists() and data_path.exists()):
        return None
    try:
        ivf = IVFIndex.load(saved_dir)
    except Exception:
        return None
    if (int(ivf.dim) != int(dim) or ivf.metric != metric
            or int(getattr(ivf, "nlist", 0)) != int(nlist)):
        return None
    stored_ids = [str(v) for v in ivf.store.idx_to_id]
    if stored_ids != [str(v) for v in ids]:
        return None
    return ivf


def build_semantic_index_pair(texts: list[str], ids: list[str], nlist: int,
                              metric: str, source: str):
    """Build an IVF index and its Brute-Force ground truth from the SAME corpus.

    Both indexes are constructed from identical embeddings/IDs so Recall@K and
    missed-boundary comparison are always meaningful. A persisted
    ``demo/saved_index`` is reused only for the built-in corpus and only when
    its IDs, dim, metric, and nlist all match the active corpus; custom
    documents always cause a fresh build.
    """
    if not texts:
        raise ValueError("Cannot build an index on an empty corpus.")
    embeddings = encode_texts(texts)
    dim = int(embeddings.shape[1])
    nlist = clamp_nlist(nlist, len(texts))

    ivf = None
    # Reuse a persisted index only for the built-in corpus and only when it
    # matches the active corpus exactly (IDs, dim, metric, nlist).
    if source == "Built-in 90 Research Papers":
        saved_dir = Path("demo/saved_index")
        ivf = _persisted_index_matches_corpus(saved_dir, ids, dim, metric, nlist)

    if ivf is None:
        ivf = IVFIndex(dim=dim, metric=metric, nlist=nlist,
                       nprobe=min(8, nlist), random_state=42)
        ivf.add_batch(ids, embeddings)
        ivf.build()

    # Brute-Force is always built fresh from the identical embeddings/IDs so
    # it stays perfectly in sync with the IVF index.
    bf = BruteForceIndex(dim=dim, metric=metric)
    bf.add_batch(ids, embeddings)
    bf.build()
    return ivf, bf, embeddings
