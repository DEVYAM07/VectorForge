# VectorForge Design Document

Technical architecture for the VectorForge v1 prototype (ACM Student Chapter IITR).

## 1. System Architecture

The core engine (`src/vectorforge/`) is organized into layered modules:

| Module | Responsibility | FR |
|--------|---------------|-----|
| `metrics.py` | Cosine / Euclidean / Dot Product + `top_k_indices` (argpartition-based) | FR2 |
| `storage.py` | `VectorStore`: float32 array store with unique ID bookkeeping & validation | FR1, FR6 |
| `base.py` | `BaseIndex` ABC + frozen `SearchResult` dataclass | all |
| `bruteforce.py` | Exact flat index; optional cosine normalization cache; save/load | FR3, FR5, FR6, FR7 |
| `kmeans.py` | From-scratch Lloyd's K-Means (Euclidean & Spherical), k-means++, chunked assignment | FR4 helper |
| `ivf.py` | IVF index with CSR-packed inverted lists; save/load | FR4, FR5, FR6, FR7 |
| `cli.py` | `argmax` CLI: `build`, `search`, `info`, `benchmark` | FR8 |

**Data flow:** `VectorStore` owns raw vectors and ID mappings → index builds search structures (flat for BruteForce; centroids + packed inverted lists for IVF) → `search` scores query vs candidates via `metrics.py` → `top_k_indices` returns best-first `SearchResult`s.

**Allowed dependencies (core engine):** Python stdlib + NumPy only. No faiss, hnswlib, annoy, chromadb, pinecone, pymilvus, sklearn, or scipy anywhere in `src/vectorforge/`.

## 2. Mathematical Formulation

All metrics are computed between a query `q` (D,) and a matrix `V` (N, D), vectorized in NumPy.

### Euclidean distance
```
d(q, v_i) = sqrt( sum_j (q_j - v_ij)^2 )
```
Lower is better (0.0 == identical). Implemented directly as `sqrt(sum((V-q)^2))`. A squared variant uses the identity `||q||^2 + ||v||^2 - 2(v.q)` with `max(dist_sq, 0)` clamping before sqrt to avoid NaN from floating-point rounding.

### Dot product
```
s(q, v_i) = q · v_i = sum_j q_j * v_ij   via V @ q
```
Higher is better.

### Cosine similarity
```
s(q, v_i) = (q · v_i) / (||q|| * ||v_i||)
```
Range [-1, 1]. Higher is better. Zero-norm vectors (query or row) yield `0.0` instead of NaN (guard threshold `1e-12`).

### L2-normalization equivalence
Cosine on raw vectors == Euclidean on L2-normalized vectors (up to monotonic transform). BruteForce caches per-row L2 norms on `build()` so cosine search becomes `(V @ q_unit) / norms` — a single matrix-vector dot product plus a divide — without allocating a duplicate (N, D) normalized matrix. IVF stores normalized packed vectors when `metric == "cosine"` (Spherical K-Means space).

## 3. Top-K Selection (`top_k_indices`)

Uses `np.argpartition` for O(N + K log K) selection instead of O(N log N) full sort:
- Euclidean: partition to the K *smallest*, then sort ascending.
- Cosine/Dot: partition to the K *largest*, then sort descending.

Clamps `k = min(k, N)`; returns empty arrays for `k == 0`.

## 4. Brute-Force Index

Stores vectors in `VectorStore`. On `build()`, optionally caches per-row L2 norms (cosine only) as a
1-D `(N,)` array — never a duplicate (N, D) matrix — so memory is not doubled. `search` validates the
query, computes the exact metric against all N vectors (O(N·D)), and returns Top-K `SearchResult`s
sorted best-first. Guarantees 100% recall.

**Persistence:** directory with `metadata.json` (index_type, dim, metric, ids) + `data.npz` (float32 vectors). `load` rebuilds an identical, search-ready index.

## 5. From-scratch K-Means (`kmeans.py`)

Lloyd's algorithm with the following design decisions:

### Chunked assignment (memory safety)
Never allocates the (N, C, D) 3D broadcasting tensor (>13 GB at N=100k, C=256, D=128). Instead processes rows in `chunk_size` blocks using 2D matmul:
- Euclidean: `dist_sq = ||x||^2 + ||c||^2 - 2(x·c)`, `argmin`.
- Cosine/Dot (Spherical K-Means): normalize data + centroids, `sims = x·c^T`, `argmax`.

### Initialization
**K-means++** from scratch: first centroid uniform, subsequent centroids sampled with probability ∝ D(x)² (squared distance to nearest existing centroid, computed chunked). `"random"` (uniform pick without replacement) is a fast fallback.

### Empty cluster handling
If a cluster receives zero points, its centroid is re-seeded from a random data point, so no NaN centroids ever occur.

### Convergence
Stop when max L2 centroid shift < `tol` (default 1e-4), up to `max_iters` (25).

### Outputs
`centroids_` (float32, C×D), `labels_` (int32, N,), `n_iter_`.

## 6. IVF Index (`ivf.py`)

### Build
1. Require ≥1 vector; clamp `effective_nlist = min(nlist, N)`.
2. Fit `KMeans` on stored vectors (L2-normalized first if cosine).
3. Sort vectors by assigned cluster label and pack contiguous arrays:
   - `centroids` (effective_nlist, D) float32
   - `packed_vectors` (N, D) float32, ordered by cluster (normalized if cosine)
   - `packed_indices` (N,) int32, packed-row → index into `idx_to_id`
   - `list_offsets` (effective_nlist+1,) int64 CSR offsets
4. Free the raw duplicate (`store.vectors`) so `packed_vectors` is canonical storage (lean memory).

### Search
1. Runtime error if not built.
2. Coarse: score query vs all `centroids`; pick `probe_count = min(nprobe, effective_nlist)` best centroids.
3. Fine: gather candidate slices from probed clusters; score query vs only those candidates (vectorized).
4. `top_k_indices` → Top-K `SearchResult`s, best-first.

**Invariant:** `nprobe == effective_nlist` scores every vector → Recall@K == 1.0 vs Brute-Force (modulo float ties), verified across cosine/euclidean/dot.

### Complexity
- Build: O(N·C·D·iters) for K-Means + O(N log N) sort.
- Search: O(C·D + (probe_count/C)·N·D) — coarse centroid scan plus fine scan over ~1/probe fraction of data.
- Space: O(C·D + N·D) for packed arrays (no duplicate raw storage).

## 7. Persistence (FR7)

Both indexes save to a directory:
- `metadata.json`: index_type, dim, metric, index-specific hyperparams, ids, is_built.
- `*.npz`: numeric arrays (float32 vectors / centroids / packed arrays / offsets).

`load` reconstructs a ready-to-search index with **zero rebuilding**. IVF does not re-store raw vectors (packed_vectors is canonical).

## 8. Experimental Findings (FR9)

Benchmark suite: clustered Gaussian mixtures, 1K/10K/100K × 128D, cosine, K=10, 200 queries (5 warm-up excluded). Plots in `benchmarks/plots/`.

### 100K × 128D (cosine)
| Config | Recall@10 | Mean Latency | Speedup | Memory | Build |
|--------|-----------|--------------|---------|--------|-------|
| Brute-Force | 1.000 | 6.10 ms | 1.0x | 51.6 MB | 0.03 s |
| IVF nlist=256, np=1 | 0.73 | 0.22 ms | 28x | 51.7 MB | 11.1 s |
| IVF nlist=256, np=8 | 0.88 | 1.10 ms | 5.6x | 51.7 MB | 10.9 s |
| IVF nlist=512, np=8 | 0.85 | 0.40 ms | 15x | 51.9 MB | 16.4 s |

Key observations:
- IVF at `nprobe == nlist` achieves **Recall@10 = 1.0** vs Brute-Force on all 3 metrics (exhaustive over every cluster).
- Recall trends monotonically upward as `nprobe` increases; at 100K, `nprobe=1` starts around 0.55–0.73 Recall@10 and climbs to ~0.90–0.98 at moderate `nprobe` with clear speedup over Brute-Force (up to ~15x at `nprobe=8`, `nlist=512`).
- At 100K, IVF memory (~51.7–51.9 MB) is **slightly higher** than Brute-Force (~51.6 MB): IVF stores `packed_vectors` plus per-cluster `centroids` and CSR `packed_indices`/`list_offsets`, whereas Brute-Force stores only the raw vectors plus a 1-D norms array (~0.4 MB). The old claim that IVF uses ~40% less memory was an artifact of Brute-Force double-caching a full (N, D) normalized matrix (~119.8 MB reported vs. ~51.6 MB honest); the corrected accounting is the honest one.
- At small N (1K), IVF overhead dominates (speedup < 1x); IVF pays off at 10K–100K.

Plots: `recall_vs_latency_100k.png`, `recall_vs_speedup_100k.png`, `scaling_latency.png`, `build_time_and_memory.png`.

## 9. Memory Footprint

Reported memory (`MB`, decimal `bytes / 1e6`) measures core NumPy index arrays only
(centroids, packed vectors/packed indices/offsets for IVF; raw vectors plus the
1-D norms array for Brute-Force). It deliberately excludes Python ID dicts/lists
and strings, and OS runtime overhead — both of which are essentially identical
for Brute Force and IVF at the same `N` and `dim`, so the comparison is an
apples-to-apples accounting of the numeric index storage.

## 10. Known Limitations

- **Static index:** no dynamic insertions/deletions after `build()` (rebuild required). Out of scope for v1.
- **Curse of dimensionality:** on uniform/high-entropy data, clustering provides little pruning; IVF degenerates toward Brute-Force cost. Clustered/embedding-like data works best.
- **Cluster imbalance:** skewed cluster sizes can make some probed lists much larger than others, hurting worst-case latency.
- **Single-threaded, exact only:** no multithreading, no HNSW/LSH/PQ quantization (planned for v2).
- IDs are serialized as strings in JSON; int IDs come back as strings on load.

## 11. Future Work (v2)

HNSW graph index, product quantization (PQ), dynamic deletions, multithreaded build/search, and a lightweight web UI.
