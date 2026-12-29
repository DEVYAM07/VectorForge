"""FR9 - Benchmark suite: Brute-Force vs IVF recall/latency/speedup/memory.

Reproduces experiments across 1K, 10K, 100K vectors at 128D and exports
results/results.csv and results/results.json plus a stdout summary table.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from vectorforge.bruteforce import BruteForceIndex
from vectorforge.ivf import IVFIndex

from datasets import standard_sizes

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K = 10
N_QUERIES = 200
WARMUP = 5
METRIC_PRIMARY = "cosine"
METRIC_SANITY = ["euclidean", "dot"]

NLIST_BY_SIZE = {
    1_000: [16, 32],
    10_000: [64, 128],
    100_000: [128, 256, 512],
}
NPROBE_SWEEP = [1, 2, 4, 8, 16, 32, 64]


def _p95(values):
    return float(np.percentile(values, 95)) if values else 0.0


def _time_queries(index, queries, k, nprobe=None, warmup=WARMUP):
    """Run queries, return (latencies_ms list excluding warmup)."""
    latencies = []
    for i, q in enumerate(queries):
        t0 = time.perf_counter()
        if nprobe is None:
            index.search(q, k=k)
        else:
            index.search(q, k=k, nprobe=nprobe)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies[warmup:]


def _recall_at_k(ivf_ids, bf_ids, k):
    bf_set = set(bf_ids[:k])
    ivf_set = set(ivf_ids[:k])
    return len(bf_set & ivf_set) / float(k)


def run_one_size(dataset, metric, nlist_values):
    rows = []
    n = dataset.n
    base = dataset.base
    queries = dataset.queries

    # ---------- Brute Force (ground truth) ----------
    ids = [f"vec_{i}" for i in range(n)]
    bf = BruteForceIndex(dim=dataset.dim, metric=metric)
    bf.add_batch(ids, base)
    t0 = time.perf_counter()
    bf.build()
    bf_build = time.perf_counter() - t0
    bf_mem = bf.memory_usage_bytes() / 1e6

    bf_lat = _time_queries(bf, queries, K)
    bf_mean = float(np.mean(bf_lat))
    bf_p95 = _p95(bf_lat)

    # Ground truth top-k ids per query.
    gt_ids = []
    for q in queries:
        res = bf.search(q, k=K)
        gt_ids.append([r.id for r in res])

    rows.append({
        "dataset": dataset.name,
        "n": n,
        "dim": dataset.dim,
        "metric": metric,
        "index": "bruteforce",
        "nlist": "",
        "nprobe": "",
        "recall_at_k": 1.0,
        "mean_latency_ms": round(bf_mean, 4),
        "p95_latency_ms": round(bf_p95, 4),
        "speedup": 1.0,
        "build_time_s": round(bf_build, 4),
        "memory_mb": round(bf_mem, 3),
    })

    # ---------- IVF ----------
    for nlist in nlist_values:
        effective_nlist = min(nlist, n)
        # Deduplicate clamped probe values so small datasets (e.g. 1000@128,
        # nlist=16) don't repeat nprobe == nlist multiple times.
        probes = sorted(set(min(p, effective_nlist) for p in NPROBE_SWEEP))
        for probe in probes:
            ivf = IVFIndex(dim=dataset.dim, metric=metric, nlist=nlist, nprobe=probe)
            ivf.add_batch(ids, base)
            t0 = time.perf_counter()
            ivf.build()
            ivf_build = time.perf_counter() - t0
            ivf_mem = ivf.memory_usage_bytes() / 1e6

            # Warmup + timed.
            _ = _time_queries(ivf, queries[:WARMUP], K, nprobe=probe)
            ivf_lat = _time_queries(ivf, queries, K, nprobe=probe)
            ivf_mean = float(np.mean(ivf_lat))
            ivf_p95 = _p95(ivf_lat)
            speedup = bf_mean / ivf_mean if ivf_mean > 0 else float("inf")

            # Recall@K vs brute force ground truth.
            total_recall = 0.0
            for qi, q in enumerate(queries):
                ivf_res = ivf.search(q, k=K, nprobe=probe)
                ivf_ids = [r.id for r in ivf_res]
                total_recall += _recall_at_k(ivf_ids, gt_ids[qi], K)
            recall = total_recall / len(queries)

            rows.append({
                "dataset": dataset.name,
                "n": n,
                "dim": dataset.dim,
                "metric": metric,
                "index": "ivf",
                "nlist": nlist,
                "nprobe": probe,
                "recall_at_k": round(recall, 4),
                "mean_latency_ms": round(ivf_mean, 4),
                "p95_latency_ms": round(ivf_p95, 4),
                "speedup": round(speedup, 2),
                "build_time_s": round(ivf_build, 4),
                "memory_mb": round(ivf_mem, 3),
            })
    return rows


def main():
    datasets = standard_sizes()
    all_rows = []

    # Primary metric: cosine across all sizes.
    for ds in datasets:
        nlist_values = NLIST_BY_SIZE[ds.n]
        print(f"\n=== {ds.name} | metric={METRIC_PRIMARY} ===")
        all_rows.extend(run_one_size(ds, METRIC_PRIMARY, nlist_values))

    # Sanity: euclidean + dot at 10K only.
    ds_10k = datasets[1]
    for metric in METRIC_SANITY:
        print(f"\n=== {ds_10k.name} | metric={metric} (sanity) ===")
        all_rows.extend(run_one_size(ds_10k, metric, NLIST_BY_SIZE[ds_10k.n]))

    # ---- Write outputs ----
    csv_path = RESULTS_DIR / "results.csv"
    json_path = RESULTS_DIR / "results.json"
    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    with open(json_path, "w") as f:
        json.dump(all_rows, f, indent=2)

    # ---- Print summary ----
    print("\n" + "=" * 100)
    print(f"{'dataset':<12} {'metric':<10} {'index':<10} {'nlist':<6} {'nprobe':<7} "
          f"{'recall@10':<10} {'mean_ms':<9} {'p95_ms':<8} {'speedup':<8} {'build_s':<8} {'mem_mb':<8}")
    print("-" * 100)
    for r in all_rows:
        print(f"{r['dataset']:<12} {r['metric']:<10} {r['index']:<10} {str(r['nlist']):<6} "
              f"{str(r['nprobe']):<7} {r['recall_at_k']:<10} {r['mean_latency_ms']:<9} "
              f"{r['p95_latency_ms']:<8} {r['speedup']:<8} {r['build_time_s']:<8} {r['memory_mb']:<8}")
    print("=" * 100)
    print(f"Wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
