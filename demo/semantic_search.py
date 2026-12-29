"""FR10 - Interactive Semantic Document Search demo.

Uses sentence-transformers (all-MiniLM-L6-v2, 384D) to embed a built-in
corpus of ~90 CS/AI/science abstracts, indexes them into VectorForge's
IVFIndex(dim=384, metric="cosine", nlist=10, nprobe=3), and persists the
index to disk to demonstrate save/load (FR7).

Run interactively:
    python demo/semantic_search.py

Non-interactive (3 sample queries, good for testing/recording):
    python demo/semantic_search.py --demo-queries
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Allow running both as `python demo/semantic_search.py` and as a module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vectorforge.bruteforce import BruteForceIndex  # noqa: E402
from vectorforge.ivf import IVFIndex  # noqa: E402
from vectorforge.metrics import top_k_indices  # noqa: E402

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "sentence-transformers is required for the demo. Install with: "
        "pip install sentence-transformers"
    ) from exc

from corpus import CORPUS  # noqa: E402

DEMO_INDEX_DIR = Path(__file__).resolve().parent / "saved_index"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
IVF_NLIST = 10
IVF_NPROBE = 3

SAMPLE_QUERIES = [
    "How do large language models learn from few examples?",
    "Distributed database transactions and consistency",
    "Protein structure prediction using deep learning",
]


def _snippet(text: str, length: int = 160) -> str:
    text = " ".join(text.split())
    return text[:length] + ("…" if len(text) > length else "")


def _recall_at_k(ivf_ids, bf_ids, k: int) -> float:
    return len(set(ivf_ids[:k]) & set(bf_ids[:k])) / float(k)


def build_or_load_index(embed_model, texts, ids):
    DEMO_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = DEMO_INDEX_DIR / "metadata.json"
    data_path = DEMO_INDEX_DIR / "index_data.npz"

    if meta_path.exists() and data_path.exists():
        print(f"[demo] Loading existing IVF index from {DEMO_INDEX_DIR}")
        index = IVFIndex.load(DEMO_INDEX_DIR)
        embeddings = embed_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return index, embeddings.astype(np.float32)

    print(f"[demo] Encoding {len(texts)} documents with {EMBED_MODEL} ...")
    embeddings = embed_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = embeddings.astype(np.float32)

    print(f"[demo] Building IVFIndex(dim={embeddings.shape[1]}, nlist={IVF_NLIST}, "
          f"nprobe={IVF_NPROBE}) ...")
    index = IVFIndex(dim=embeddings.shape[1], metric="cosine",
                     nlist=IVF_NLIST, nprobe=IVF_NPROBE, random_state=42)
    index.add_batch(ids, embeddings)
    index.build()
    index.save(DEMO_INDEX_DIR)
    print(f"[demo] Index saved to {DEMO_INDEX_DIR}")
    return index, embeddings


def run_demo_queries(index, embed_model, texts, ids, bf_index, embeddings):
    print("\n===== Demo Queries (non-interactive) =====\n")
    for q in SAMPLE_QUERIES:
        _run_single(q, index, embed_model, texts, ids, bf_index, embeddings)
        print()


def _run_single(query, index, embed_model, texts, ids, bf_index, embeddings):
    q_emb = embed_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    q_emb = q_emb.astype(np.float32)

    # IVF search + latency.
    t0 = time.perf_counter()
    ivf_results = index.search(q_emb, k=TOP_K, nprobe=IVF_NPROBE)
    ivf_ms = (time.perf_counter() - t0) * 1000.0

    # Exact Brute-Force for Recall@K comparison.
    bf_results = bf_index.search(q_emb, k=TOP_K)
    recall = _recall_at_k([r.id for r in ivf_results], [r.id for r in bf_results], TOP_K)

    id_to_text = {e["id"]: e for e in texts}
    print(f"Query: {query!r}")
    print(f"  IVF latency: {ivf_ms:.2f} ms  |  Recall@{TOP_K} vs Brute-Force: {recall:.2f}")
    for rank, r in enumerate(ivf_results, 1):
        entry = id_to_text[r.id]
        print(f"  {rank}. [{r.score:.4f}] {entry['title']} ({entry['category']})")
        print(f"     {_snippet(entry['abstract'])}")


def interactive_loop(index, embed_model, texts, ids, bf_index, embeddings):
    id_to_text = {e["id"]: e for e in texts}
    print("\n===== Interactive Semantic Search =====")
    print("Type a natural-language query and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        _run_single(query, index, embed_model, texts, ids, bf_index, embeddings)
        print()


def main():
    parser = argparse.ArgumentParser(description="VectorForge Semantic Search Demo (FR10)")
    parser.add_argument("--demo-queries", action="store_true",
                        help="Run 3 sample queries and exit (no interactive loop)")
    args = parser.parse_args()

    texts = CORPUS
    ids = [e["id"] for e in texts]

    embed_model = SentenceTransformer(EMBED_MODEL)
    index, embeddings = build_or_load_index(embed_model, [e["abstract"] for e in texts], ids)

    # Exact Brute-Force ground truth for recall reporting (built once in memory).
    bf_index = BruteForceIndex(dim=embeddings.shape[1], metric="cosine")
    bf_index.add_batch(ids, embeddings)
    bf_index.build()

    if args.demo_queries:
        run_demo_queries(index, embed_model, texts, ids, bf_index, embeddings)
    else:
        interactive_loop(index, embed_model, texts, ids, bf_index, embeddings)


if __name__ == "__main__":
    main()
