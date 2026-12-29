"""FR8 - Command-line interface for VectorForge.

Runnable via ``python -m vectorforge.cli``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np

from .bruteforce import BruteForceIndex
from .ivf import IVFIndex

IndexType = Literal["bruteforce", "ivf"]


def _load_vectors(path: Path) -> np.ndarray:
    arr = np.load(path)
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float32)
    # .npz archive: take first array.
    return arr[arr.files[0]].astype(np.float32)


def _load_ids(path: Path | None, n: int) -> list[str]:
    if path is None:
        return [f"id_{i}" for i in range(n)]
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        ids = data.get("ids", [])
    else:
        ids = data
    if len(ids) != n:
        raise ValueError(f"IDs file has {len(ids)} entries, expected {n}")
    return [str(v) for v in ids]


def _build_index(index_type: IndexType, dim: int, metric: str, nlist: int,
                 nprobe: int) -> BruteForceIndex | IVFIndex:
    if index_type == "bruteforce":
        return BruteForceIndex(dim=dim, metric=metric)  # type: ignore[arg-type]
    return IVFIndex(dim=dim, metric=metric, nlist=nlist, nprobe=nprobe)  # type: ignore[arg-type]


def cmd_build(args: argparse.Namespace) -> int:
    vectors = _load_vectors(Path(args.vectors))
    ids = _load_ids(Path(args.ids) if args.ids else None, vectors.shape[0])

    index = _build_index(args.index_type, vectors.shape[1], args.metric,
                         args.nlist, args.nprobe)
    index.add_batch(ids, vectors)

    t0 = time.perf_counter()
    index.build()
    build_secs = time.perf_counter() - t0

    out = Path(args.output)
    index.save(out)
    print(f"Built {args.index_type} index ({len(index)} vectors, {vectors.shape[1]}D, "
          f"metric={args.metric}) in {build_secs:.3f}s -> {out}")
    print(f"Memory: {index.memory_usage_bytes() / 1e6:.2f} MB")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    index_path = Path(args.index)
    meta_path = index_path / "metadata.json"
    if not meta_path.exists():
        print(f"Error: not a saved index directory: {index_path}", file=sys.stderr)
        return 1
    with open(meta_path) as f:
        meta = json.load(f)

    index_type = meta["index_type"]
    if index_type == "bruteforce":
        from .bruteforce import BruteForceIndex
        index = BruteForceIndex.load(index_path)
    elif index_type == "ivf":
        from .ivf import IVFIndex
        index = IVFIndex.load(index_path)
    else:
        print(f"Error: unknown index type {index_type}", file=sys.stderr)
        return 1

    if args.query_file:
        query = _load_vectors(Path(args.query_file))
        if query.ndim != 1 or query.shape[0] != index.dim:
            # Allow (1, D) single query.
            if query.ndim == 2 and query.shape[0] == 1:
                query = query[0]
            else:
                print(f"Error: query must be shape ({index.dim},)", file=sys.stderr)
                return 1
    elif args.query_json:
        query = np.array(json.loads(args.query_json), dtype=np.float32)
    else:
        print("Error: provide --query-file or --query-json", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    kwargs = {}
    if index_type == "ivf":
        kwargs["nprobe"] = args.nprobe
    results = index.search(query, k=args.k, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Top-{args.k} results (query latency: {elapsed_ms:.2f} ms):")
    for rank, r in enumerate(results, 1):
        print(f"  {rank}. {r.id}  score={r.score:.6f}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    index_path = Path(args.index)
    meta_path = index_path / "metadata.json"
    if not meta_path.exists():
        print(f"Error: not a saved index directory: {index_path}", file=sys.stderr)
        return 1
    with open(meta_path) as f:
        meta = json.load(f)

    index_type = meta["index_type"]
    if index_type == "bruteforce":
        from .bruteforce import BruteForceIndex
        index = BruteForceIndex.load(index_path)
    else:
        from .ivf import IVFIndex
        index = IVFIndex.load(index_path)

    print(f"Index type : {index_type}")
    print(f"Vectors    : {len(index)}")
    print(f"Dimension  : {index.dim}")
    print(f"Metric     : {index.metric}")
    print(f"Built      : {index.is_built}")
    if index_type == "ivf":
        print(f"nlist      : {meta.get('nlist')} (effective {meta.get('effective_nlist')})")
        print(f"nprobe     : {meta.get('nprobe')}")
    print(f"Memory     : {index.memory_usage_bytes() / 1e6:.2f} MB")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    # Delegate to the benchmark suite.
    import runpy
    from pathlib import Path as _P
    bench = _P(__file__).resolve().parent.parent.parent / "benchmarks" / "run_benchmarks.py"
    if not bench.exists():
        print(f"Error: benchmark script not found: {bench}", file=sys.stderr)
        return 1
    sys.argv = ["run_benchmarks.py"]
    runpy.run_path(str(bench), run_name="__main__")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vectorforge", description="VectorForge CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build an index from a .npy vector file")
    p_build.add_argument("--vectors", required=True, help="Path to .npy vectors (N, D)")
    p_build.add_argument("--ids", help="Optional JSON file with N ids")
    p_build.add_argument("--index-type", choices=["bruteforce", "ivf"], default="bruteforce",
                         dest="index_type")
    p_build.add_argument("--metric", choices=["cosine", "euclidean", "dot"], default="cosine")
    p_build.add_argument("--nlist", type=int, default=64)
    p_build.add_argument("--nprobe", type=int, default=8)
    p_build.add_argument("--output", required=True, help="Output index directory")
    p_build.set_defaults(func=cmd_build)

    p_search = sub.add_parser("search", help="Search a saved index")
    p_search.add_argument("--index", required=True, help="Saved index directory")
    p_search.add_argument("--query-file", help="Path to .npy query (D,)")
    p_search.add_argument("--query-json", help="JSON array query vector")
    p_search.add_argument("--k", type=int, default=10)
    p_search.add_argument("--nprobe", type=int, default=None, help="IVF nprobe override")
    p_search.set_defaults(func=cmd_search)

    p_info = sub.add_parser("info", help="Print saved index metadata")
    p_info.add_argument("--index", required=True, help="Saved index directory")
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("benchmark", help="Run the benchmark suite")
    p_bench.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
