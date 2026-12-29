# VectorForge

A from-scratch vector search engine in **Python + NumPy** — exact Brute-Force
baseline plus an IVF-Flat approximate index — with an interactive Streamlit
studio (**VectorForge Studio**) for side-by-side comparison, recall@K, and
IVF probe inspection. No FAISS, no HNSW, no scikit-learn.

## Key Features

| Capability | Detail |
|---|---|
| **Brute-Force exact search** | `BruteForceIndex` — O(N·D) flat scan, 100% recall ground truth. |
| **IVF-Flat approximate search** | `IVFIndex` — K-Means centroid quantizer with CSR-packed inverted lists and coarse-to-fine probing. |
| **Metrics** | Cosine similarity, Euclidean (L2) distance, and dot product. |
| **Deterministic Top-K** | Rounded-score (`round(..., 6)`) + **natural numeric ID order** + row index, shared identically by Brute-Force and IVF. `nprobe == nlist` yields `Recall@K == 1.00` with identical ordered Top-K IDs. |
| **Search API** | `search(query, k)` returning `SearchResult(id, score)`. |
| **Persistence** | `save()` / `load()` to disk with round-trip fidelity (FR6/FR7). |
| **VectorForge Studio** | Streamlit app (`web/app.py`) with 4 tabs: Semantic Text & Document Search, Universal Query Playground, How IVF Works (2D), Benchmarks & Telemetry. |
| **CLI** | `python -m vectorforge.cli` — `build`, `search`, `info`, `benchmark`. |
| **Benchmarks** | `benchmarks/run_benchmarks.py` — 1K/10K/100K × 128D recall/latency/speedup/memory. |

## Core engine dependency boundary

`src/vectorforge/` is **100% pure Python standard library + NumPy only** — no web,
ML, or plotting imports. The optional Streamlit UI and sentence-transformers
embedding live in `web/` and `demo/` and are not part of the core engine.

## How IVF-Flat & deterministic ranking work

### IVF-Flat is full-precision, not quantization

IVF-Flat here stores the original full-precision `float32` vectors and assigns
each vector to exactly one K-Means cluster (a Voronoi partition). At search
time it scores the query against all centroids, probes the top-`nprobe`
clusters, and re-ranks only the vectors inside those lists. Because every
vector belongs to exactly one probed cluster when `nprobe == nlist`, IVF scans
100% of the index and matches Brute-Force exactly (`Recall@K == 1.00`). This is
**IVF-Flat**, not product quantization (PQ) or scalar quantization (SQ8) — no
codes are stored and no lossy compression is applied.

### Deterministic Top-K tie-breaking

Both Brute-Force and IVF use the shared `rank_top_k` helper
(`src/vectorforge/metrics.py`). The returned `float32` scores are **never
modified**; rounding is applied only inside the comparison sort key:

1. **Primary** — `round(float(score), 6)`, negated for similarity metrics
   (`cosine`, `dot`) so higher sorts first; raw for distance metrics
   (`euclidean`) so lower sorts first. The 1e-6 grid absorbs float32
   computation drift (~1e-7) between equivalent code paths without collapsing
   genuinely distinct rankings.
2. **Secondary** — ID in **natural numeric order** (`doc_0`, `doc_1`,
   `doc_2`, `doc_9`, `doc_16`). Plain string sorting would wrongly place
   `doc_16` before `doc_2`. Pure integer IDs sort numerically; mixed prefixes
   compare text then number; leading-zero ties (`doc_02` vs `doc_2`) fall back
   to the raw string for a total order.
3. **Tertiary** — original row index, guaranteeing a total order.

This eliminates the `np.argpartition`-before-sort arbitrary tie resolution and
the BF/IVF float32 drift that previously caused rank swaps and `Recall@K < 1.0`
at `nprobe == nlist`.

## Architecture & project structure

```
VectorForge/
├── pyproject.toml            # packaging (setuptools), numpy dependency
├── requirements.txt          # core: numpy
├── web/requirements.txt      # UI extra: streamlit, plotly, pandas
├── README.md
├── DESIGN.md                 # detailed design notes
├── src/vectorforge/          # core engine (stdlib + NumPy only)
│   ├── __init__.py
│   ├── base.py               # BaseIndex + SearchResult
│   ├── metrics.py            # cosine/euclidean/dot + rank_top_k (deterministic)
│   ├── storage.py            # VectorStore (float32, unique IDs)
│   ├── bruteforce.py         # BruteForceIndex (FR3)
│   ├── ivf.py                # IVFIndex + CSR inverted lists (FR4)
│   ├── kmeans.py             # from-scratch K-Means (FR4 helper)
│   └── cli.py                # build/search/info/benchmark (FR8)
├── tests/                    # pytest suite (88 tests)
├── benchmarks/               # FR9: run_benchmarks.py, datasets.py, results/
├── demo/                     # FR10: semantic_search.py, corpus.py, saved_index/
└── web/                      # optional Streamlit studio (web/app.py, web/utils.py)
```

## Installation

```bash
# Clone
git clone https://github.com/DEVYAM07/VectorForge.git
cd VectorForge

# Core engine only (NumPy)
pip install -e .

# Include the web/Streamlit extra
pip install -e ".[web]"

# Optional: sentence-transformers for Tab 1 text embedding and the demo
pip install sentence-transformers
```

Python >= 3.9 is required.

## Quickstart

### Python API
```python
import numpy as np
from vectorforge import BruteForceIndex, IVFIndex

vectors = np.random.default_rng(0).normal(size=(1000, 128)).astype(np.float32)
ids = [f"vec_{i}" for i in range(1000)]

# Brute-Force (exact)
bf = BruteForceIndex(dim=128, metric="cosine")
bf.add_batch(ids, vectors)
bf.build()
bf_res = bf.search(query, k=10)

# IVF-Flat (approximate; nprobe == nlist == nlist => Recall@K == 1.00)
ivf = IVFIndex(dim=128, metric="cosine", nlist=64, nprobe=64, random_state=42)
ivf.add_batch(ids, vectors)
ivf.build()
ivf_res = ivf.search(query, k=10, nprobe=64)
```

### Launch VectorForge Studio (Streamlit)
```bash
streamlit run web/app.py --server.port 8501
```

Tabs:
1. **Semantic Text & Document Search** — natural-language queries over the
   built-in 90-paper corpus or your own TXT/CSV/JSON uploads.
2. **Universal Query Playground** — any query type/dimension (`.npy`, `.npz`,
   numeric `.csv`).
3. **How IVF Works (2D)** — interactive probed-vs-skipped cluster visualization.
4. **Benchmarks & Telemetry** — charts from `benchmarks/results/`.

### CLI
```bash
python -m vectorforge.cli build --vectors vectors.npy --ids ids.json \
    --index-type ivf --metric cosine --nlist 64 --nprobe 8 --output my_index
python -m vectorforge.cli search --index my_index --query-json "[...]" --k 10 --nprobe 8
python -m vectorforge.cli info --index my_index
```

### Benchmarks
```bash
python benchmarks/run_benchmarks.py
# writes benchmarks/results/results.csv and results.json
```

## Usage notes

* **Tab 1 (text/documents)** handles TXT, CSV, and JSON uploads plus the
  built-in 90-paper corpus (requires `sentence-transformers`). Tab 2 expects
  numeric vector matrices (`.npy`, `.npz`, or numeric `.csv`).
* On small datasets IVF may show <1× speedup versus Brute-Force because the
  per-query routing overhead dominates; IVF's advantage grows with N.
* `nprobe == nlist` scans the full index and reproduces Brute-Force exactly
  (`Recall@K == 1.00`). Lower `nprobe` trades recall for speed.
* Returned scores are always the raw `float32` values; display rounding in the
  Studio UI is cosmetic only.

## Testing & verification

```bash
python -m pytest -v
```

Latest verified result: **88 passed**. The core engine uses only the Python
standard library and NumPy (verified by an import scan on `src/vectorforge/`).

No `LICENSE` file is present in this repository, so no license is stated.
```
