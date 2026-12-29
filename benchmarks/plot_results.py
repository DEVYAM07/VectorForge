"""Publication-quality benchmark plots from results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _load():
    with open(RESULTS_DIR / "results.json") as f:
        return json.load(f)


def _ivf_rows(rows, metric, n):
    return [r for r in rows if r["index"] == "ivf" and r["metric"] == metric and r["n"] == n]


def _bf_row(rows, metric, n):
    for r in rows:
        if r["index"] == "bruteforce" and r["metric"] == metric and r["n"] == n:
            return r
    return None


def plot_recall_vs_latency_100k(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    n = 100_000
    markers = {128: "o", 256: "s", 512: "^"}
    for nlist in (128, 256, 512):
        sub = [r for r in _ivf_rows(rows, "cosine", n) if r["nlist"] == nlist]
        sub.sort(key=lambda r: r["nprobe"])
        if not sub:
            continue
        ax.plot([r["mean_latency_ms"] for r in sub],
                [r["recall_at_k"] for r in sub],
                marker=markers[nlist], label=f"nlist={nlist}", linewidth=1.6)
    bf = _bf_row(rows, "cosine", n)
    ax.axvline(bf["mean_latency_ms"], color="k", linestyle="--", linewidth=1.2,
               label="Brute-Force (recall=1.0)")
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Mean Query Latency (ms)")
    ax.set_ylabel("Recall@10")
    ax.set_title("IVF Recall@10 vs. Latency (100K x 128D, cosine)")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "recall_vs_latency_100k.png", dpi=150)
    plt.close(fig)


def plot_recall_vs_speedup_100k(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    n = 100_000
    markers = {128: "o", 256: "s", 512: "^"}
    for nlist in (128, 256, 512):
        sub = [r for r in _ivf_rows(rows, "cosine", n) if r["nlist"] == nlist]
        sub.sort(key=lambda r: r["nprobe"])
        if not sub:
            continue
        ax.plot([r["speedup"] for r in sub],
                [r["recall_at_k"] for r in sub],
                marker=markers[nlist], label=f"nlist={nlist}", linewidth=1.6)
    ax.set_xlabel("Speedup over Brute-Force (x)")
    ax.set_ylabel("Recall@10")
    ax.set_title("IVF Recall@10 vs. Speedup (100K x 128D, cosine)")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "recall_vs_speedup_100k.png", dpi=150)
    plt.close(fig)


def plot_scaling_latency(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sizes = [1_000, 10_000, 100_000]
    bf_lat = []
    ivf_lat = []
    for n in sizes:
        bf = _bf_row(rows, "cosine", n)
        bf_lat.append(bf["mean_latency_ms"] if bf else float("nan"))
        # Representative IVF: largest nprobe available at each size.
        sub = _ivf_rows(rows, "cosine", n)
        best = max(sub, key=lambda r: r["nprobe"]) if sub else None
        ivf_lat.append(best["mean_latency_ms"] if best else float("nan"))
    x = np.arange(len(sizes))
    w = 0.35
    ax.bar(x - w / 2, bf_lat, w, label="Brute-Force", color="#4c72b0")
    ax.bar(x + w / 2, ivf_lat, w, label="IVF (nprobe=nlist)", color="#55a868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n//1000}K" for n in sizes])
    ax.set_yscale("log")
    ax.set_ylabel("Mean Query Latency (ms, log scale)")
    ax.set_title("Query Latency Scaling: Brute-Force vs IVF (cosine, K=10)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "scaling_latency.png", dpi=150)
    plt.close(fig)


def plot_build_time_and_memory(rows):
    fig, axes = plt.subplots(1, 2)
    fig.set_size_inches(10, 4.5)
    sizes = [1_000, 10_000, 100_000]
    x = np.arange(len(sizes))

    bf_build = [(_bf_row(rows, "cosine", n) or {}).get("build_time_s", float("nan")) for n in sizes]
    bf_mem = [(_bf_row(rows, "cosine", n) or {}).get("memory_mb", float("nan")) for n in sizes]

    ax = axes[0]
    ax.bar(x, bf_build, color="#4c72b0", label="Brute-Force build")
    # IVF build: pick representative config per size.
    ivf_build = []
    for n in sizes:
        sub = _ivf_rows(rows, "cosine", n)
        if sub:
            ivf_build.append(sub[0]["build_time_s"])
        else:
            ivf_build.append(float("nan"))
    ax.bar(x + 0.35, ivf_build, width=0.35, color="#55a868", label="IVF build (rep.)")
    ax.set_xticks(x + 0.175)
    ax.set_xticklabels([f"{n//1000}K" for n in sizes])
    ax.set_ylabel("Build Time (s)")
    ax.set_title("Index Construction Time")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()

    ax = axes[1]
    ax.bar(x, bf_mem, color="#4c72b0", label="Brute-Force")
    ivf_mem = []
    for n in sizes:
        sub = _ivf_rows(rows, "cosine", n)
        ivf_mem.append(sub[0]["memory_mb"] if sub else float("nan"))
    ax.bar(x + 0.35, ivf_mem, width=0.35, color="#55a868", label="IVF (rep.)")
    ax.set_xticks(x + 0.175)
    ax.set_xticklabels([f"{n//1000}K" for n in sizes])
    ax.set_ylabel("Memory (MB)")
    ax.set_title("Index Memory Consumption")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()

    fig.suptitle("Build Time and Memory vs. Dataset Size (cosine)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "build_time_and_memory.png", dpi=150)
    plt.close(fig)


def main():
    rows = _load()
    plot_recall_vs_latency_100k(rows)
    plot_recall_vs_speedup_100k(rows)
    plot_scaling_latency(rows)
    plot_build_time_and_memory(rows)
    print(f"Saved 4 plots to {PLOTS_DIR}")
    for p in sorted(PLOTS_DIR.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
