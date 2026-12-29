"""VectorForge Studio — interactive web interface (Streamlit).

Run with:  streamlit run web/app.py

The core engine under ``src/vectorforge/`` remains stdlib + NumPy only. This
module (the optional ``web`` extra) imports Streamlit, Plotly, Pandas, and
optionally sentence-transformers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure the repo root (for the ``demo`` package) and ``src`` (for the core
# engine when not installed) are importable regardless of the CWD.
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in __import__("sys").path:
        __import__("sys").path.insert(0, _p)

from vectorforge.bruteforce import BruteForceIndex
from vectorforge.ivf import IVFIndex

import web.utils as U

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="VectorForge Studio",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_TITLE = "VectorForge Studio"
COMPLIANCE_BADGE = "Core Engine: Pure NumPy + stdlib | float32"

PRESET_QUERIES = [
    "How do large language models learn from few examples?",
    "Distributed database transactions and consistency",
    "Protein structure prediction using deep learning",
    "GPT3",
    "GPT-3 large language model",
]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar() -> None:
    with st.sidebar:
        st.title("🔍 VectorForge Studio")
        st.caption("Brute-Force + IVF vector search engine")
        st.divider()
        st.subheader("Engine status")
        st.success("Core engine loaded")
        st.code(COMPLIANCE_BADGE, language=None)
        st.write("Allowed dependencies: Python stdlib + NumPy only.")
        st.divider()
        st.subheader("About")
        st.markdown(
            "- **Tab 1:** Semantic text & document search\n"
            "- **Tab 2:** Universal query playground (any type / dim)\n"
            "- **Tab 3:** How IVF works — 2D visual explainer\n"
            "- **Tab 4:** Benchmarks & engine telemetry"
        )


render_sidebar()


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _kpi(label: str, value, delta=None, delta_color="normal") -> None:
    st.metric(label, value, delta=delta, delta_color=delta_color, width="content")


def _search_pair(ivf: IVFIndex, bf: BruteForceIndex, query: np.ndarray, k: int,
                 nprobe: int):
    """Run IVF + Brute-Force search, return results, latencies, recall, probe info."""
    t0 = time.perf_counter()
    ivf_results = ivf.search(query, k=k, nprobe=nprobe)
    ivf_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    bf_results = bf.search(query, k=k)
    bf_ms = (time.perf_counter() - t0) * 1000.0

    ivf_ids = [r.id for r in ivf_results]
    bf_ids = [r.id for r in bf_results]
    recall = U.recall_at_k(ivf_ids, bf_ids, k)

    probe = U.inspect_ivf_probe(ivf, query, nprobe) if isinstance(ivf, IVFIndex) else None

    return ivf_results, bf_results, ivf_ms, bf_ms, recall, probe


def _build_bf_from_ivf(ivf: IVFIndex) -> BruteForceIndex:
    """Reconstruct raw vectors from packed IVF arrays and build a Brute-Force index.

    IVF stores ``packed_vectors`` (canonical) and ``packed_indices`` (packed-row
    -> index into idx_to_id). Inverting the permutation recovers the original
    (N, D) array so an exact Brute-Force ground truth can always be built
    alongside an IVF index, even for indexes loaded from disk.
    """
    vectors = np.empty((len(ivf), ivf.dim), dtype=np.float32)
    vectors[ivf.packed_indices] = ivf.packed_vectors
    ids = [str(v) for v in ivf.store.idx_to_id]
    bf = BruteForceIndex(dim=ivf.dim, metric=ivf.metric)
    bf.add_batch(ids, vectors)
    bf.build()
    return bf


def _ensure_pair(index, metric: str, nlist: int):
    """Return (ivf, bf, summary) for the active index, building BF alongside."""
    if isinstance(index, IVFIndex):
        ivf = index
        bf = _build_bf_from_ivf(ivf)
    else:
        bf = index
        vectors = np.empty((len(bf), bf.dim), dtype=np.float32)
        for i, vid in enumerate(bf.store.idx_to_id):
            vectors[i] = bf.store.get_vector(vid)
        ivf = IVFIndex(dim=bf.dim, metric=bf.metric, nlist=nlist,
                       nprobe=min(8, nlist), random_state=42)
        ivf.add_batch([str(v) for v in bf.store.idx_to_id], vectors)
        ivf.build()
    summary = U.index_summary(ivf)
    return ivf, bf, summary


def _results_table(ivf_results, bf_results, k: int):
    """Build a side-by-side comparison dataframe with match flags."""
    bf_ids = [r.id for r in bf_results]
    bf_id_set = set(bf_ids)
    bf_score_by_id = {r.id: r.score for r in bf_results}

    rows = []
    for rank, r in enumerate(ivf_results, 1):
        matched = r.id in bf_id_set
        rows.append({
            "Rank": rank,
            "ID": r.id,
            "IVF Score": round(r.score, 6),
            "BF Score": round(bf_score_by_id.get(r.id, float("nan")), 6)
            if r.id in bf_id_set else "—",
            "Match vs BF": "✓" if matched else "✗",
        })
    # Missed boundary items: BF top-K not retrieved by IVF.
    ivf_id_set = {r.id for r in ivf_results}
    missed = [(rank, rid) for rank, rid in enumerate(bf_ids, 1) if rid not in ivf_id_set]
    return rows, missed


def _plotly_probe_bars(probe: dict) -> go.Figure:
    centroids = probe["probed_centroids"]
    if not centroids:
        fig = go.Figure()
        fig.add_annotation(text="No probed clusters", x=0.5, y=0.5, showarrow=False)
        return fig
    ids = [f"c{c['centroid_id']}" for c in centroids]
    scores = [c["score"] for c in centroids]
    counts = [c["vectors_in_list"] for c in centroids]

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Centroid score vs query", "Vectors per probed list"))
    fig.add_trace(go.Bar(x=ids, y=scores, name="Centroid score",
                         marker_color="#2563eb"), row=1, col=1)
    fig.add_trace(go.Bar(x=ids, y=counts, name="Vectors in list",
                         marker_color="#0ea5e9"), row=1, col=2)
    fig.update_xaxes(tickangle=45)
    fig.update_layout(showlegend=False, height=300, margin=dict(t=40, b=80, l=40, r=40))
    return fig


# --------------------------------------------------------------------------- #
# Tab 1 — Semantic Text & Document Search
# --------------------------------------------------------------------------- #
def _semantic_dataset_options() -> list[str]:
    return ["Built-in 90 Research Papers", "Custom User Documents"]


def _load_builtin_corpus() -> tuple[list[str], list[str]]:
    from demo.corpus import CORPUS
    texts = [e["abstract"] for e in CORPUS]
    ids = [e["id"] for e in CORPUS]
    return texts, ids




def render_tab1() -> None:
    st.header("Tab 1 — Semantic Text & Document Search")
    st.caption("Natural-language queries over embedded documents. "
               "Embeddings via ``all-MiniLM-L6-v2`` (384D, float32).")

    available, exc = U.sentence_transformers_available()
    if not available:
        st.warning(
            "``sentence-transformers`` is not installed, so text embedding is "
            "unavailable in this tab. Install the web extra "
            "(`pip install -e \".[web]\"`) to enable Tab 1. "
            "Tabs 2–4 work fully offline."
        )
        return

    dataset = st.radio("Dataset source", _semantic_dataset_options(),
                       horizontal=True, key="t1_dataset")

    texts, ids = [], []
    if dataset == "Built-in 90 Research Papers":
        texts, ids = _load_builtin_corpus()
        st.caption(f"{len(texts)} built-in research-paper abstracts (demo/corpus.py).")
    else:
        st.subheader("Custom User Documents")
        paste = st.text_area("Paste documents (one per line)", height=160,
                             key="t1_paste",
                             placeholder="Document one text...\nDocument two text...\n")
        uploaded = st.file_uploader("Or upload .txt / .csv / .json",
                                    type=["txt", "csv", "json"], key="t1_upload")
        if uploaded is not None:
            import tempfile
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(uploaded.getbuffer())
                tmp_path = f.name
            try:
                if suffix == ".txt":
                    texts = U.load_texts(tmp_path)
                elif suffix == ".csv":
                    texts = U.load_texts(tmp_path)
                else:
                    texts = U.load_texts(tmp_path)
                ids = [f"doc_{i}" for i in range(len(texts))]
                st.success(f"Loaded {len(texts)} documents from {uploaded.name}.")
            finally:
                try:
                    Path(tmp_path).unlink()
                except Exception:
                    pass
        elif paste.strip():
            texts = [t.strip() for t in paste.splitlines() if t.strip()]
            ids = [f"doc_{i}" for i in range(len(texts))]
            st.caption(f"{len(texts)} documents from pasted text.")

    if not texts:
        st.info("Provide documents to build the index.")
        return

    st.subheader("Controls")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric = st.selectbox("Similarity metric", ["cosine", "euclidean", "dot"],
                              key="t1_metric")
    with c2:
        k = st.slider("Top-K (k)", 1, 20, 10, key="t1_k")
    with c3:
        nlist = st.number_input("nlist", min_value=1, max_value=len(texts),
                                value=min(10, len(texts)), step=1, key="t1_nlist")
    with c4:
        st.write("")
        if st.button("Rebuild index", key="t1_rebuild", width="stretch"):
            st.session_state.t1_rebuild_requested = True

    nlist = int(U.clamp_nlist(nlist, len(texts)))
    effective_nlist = min(nlist, len(texts))
    nprobe = st.slider("Live nprobe", 1, effective_nlist,
                       value=min(8, effective_nlist), key="t1_nprobe")

    # Preset query buttons.
    st.write("**Quick-click preset queries:**")
    btn_cols = st.columns(len(PRESET_QUERIES))
    for i, q in enumerate(PRESET_QUERIES):
        with btn_cols[i]:
            if st.button(q, key=f"t1_preset_{i}", width="stretch"):
                st.session_state.t1_query = q

    query = st.text_input("Free-form query (any natural language)",
                          key="t1_query",
                          placeholder="e.g. How do large language models learn from few examples?")

    # Rebuild trigger: corpus/config fingerprint changed or Rebuild clicked.
    fingerprint = U.dataset_fingerprint(dataset, metric, nlist, ids, texts)
    rebuild_requested = bool(st.session_state.get("t1_rebuild_requested", False))
    if (st.session_state.get("t1_fingerprint") != fingerprint
            or rebuild_requested):
        st.session_state.t1_rebuild_requested = False
        with st.spinner("Encoding documents & building index..."):
            ivf, bf, embeddings = U.build_semantic_index_pair(
                texts, ids, nlist, metric, dataset)
        st.session_state.t1_ivf = ivf
        st.session_state.t1_bf = bf
        st.session_state.t1_texts = texts
        st.session_state.t1_ids = ids
        st.session_state.t1_embeddings = embeddings
        st.session_state.t1_fingerprint = fingerprint
    ivf = st.session_state.t1_ivf
    bf = st.session_state.t1_bf

    # Synchronization guard: never compare indexes built from different corpora.
    ok, msg = U.validate_index_pair(ivf, bf)
    if not ok:
        st.error(msg)
        st.info("Click **Rebuild index** to reconstruct both indexes from the active corpus.")
        return

    if not query.strip():
        st.info("Enter a query (or click a preset) to see results.")
        return

    q_emb = U.encode_texts([query.strip()])[0]

    ivf_results, bf_results, ivf_ms, bf_ms, recall, probe = _search_pair(
        ivf, bf, q_emb, int(k), int(nprobe))
    speedup = bf_ms / ivf_ms if ivf_ms > 0 else float("inf")

    st.subheader("Results")
    kc1, kc2, kc3, kc4, kc5 = st.columns(5)
    with kc1:
        _kpi("IVF Latency (ms)", f"{ivf_ms:.2f}")
    with kc2:
        _kpi("Brute-Force Latency (ms)", f"{bf_ms:.2f}")
    with kc3:
        _kpi("Speedup", f"{speedup:.2f}x")
    with kc4:
        _kpi(f"Recall@{k}", f"{recall:.2f}")
    with kc5:
        scanned = probe["total_candidates_scanned"] if probe else 0
        total = probe["index_size"] if probe else 0
        _kpi("Vectors Scanned", f"{scanned} / {total}",
             delta=f"{probe['percent_scanned']:.1f}% of index" if probe else None)

    col_ivf, col_bf = st.columns(2)
    with col_ivf:
        st.markdown("### IVF Approximate Results")
        rows, missed = _results_table(ivf_results, bf_results, int(k))
        st.dataframe(rows, width="stretch", hide_index=True)
    with col_bf:
        st.markdown("### Brute-Force Exact Ground Truth")
        bf_rows = [{"Rank": rank, "ID": r.id, "Score": round(r.score, 6)}
                   for rank, r in enumerate(bf_results, 1)]
        st.dataframe(bf_rows, width="stretch", hide_index=True)

    if missed:
        st.warning(
            "Missed boundary items (in Brute-Force Top-K but not IVF): "
            + ", ".join(f"#{rank} {rid}" for rank, rid in missed)
            + ". Raise ``nprobe`` to recover them."
        )

    with st.expander("Under the Hood: Query Vector & Probed Clusters", expanded=False):
        st.markdown("**Query vector**")
        qc1, qc2, qc3 = st.columns(3)
        with qc1:
            _kpi("Shape", f"{tuple(q_emb.shape)}")
        with qc2:
            _kpi("Dtype", "float32")
        with qc3:
            _kpi("L2 norm", f"{float(np.linalg.norm(q_emb)):.4f}")
        st.caption("First 12 values: " +
                   ", ".join(f"{v:.4f}" for v in q_emb[:12]))

        st.markdown("**Probed centroids** (selected by coarse scoring over all centroids)")
        st.dataframe(probe["probed_centroids"], width="stretch", hide_index=True)
        st.plotly_chart(_plotly_probe_bars(probe), width="stretch")


# --------------------------------------------------------------------------- #
# Tab 2 — Universal Query Playground
# --------------------------------------------------------------------------- #
def _generate_synthetic(n, dim, n_clusters, spread, noise, metric, seed=42):
    rng = np.random.default_rng(seed)
    n_clusters = min(n_clusters, n)
    centers = rng.normal(size=(n_clusters, dim)).astype(np.float32)
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * (np.sqrt(dim) * 2.0)
    base = np.empty((n, dim), dtype=np.float32)
    labels = rng.integers(0, n_clusters, size=n)
    for c in range(n_clusters):
        mask = labels == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        base[mask] = rng.normal(loc=centers[c], scale=spread, size=(cnt, dim)).astype(np.float32)
    if noise > 0:
        base = base + rng.normal(scale=noise, size=(n, dim)).astype(np.float32)
    return base


def render_tab2() -> None:
    st.header("Tab 2 — Universal Query Playground")
    st.caption("General-purpose vector search: any query type, any dimension, "
               "not limited to text.")

    st.subheader("1. Index Source")
    source = st.radio(
        "Index source",
        ["Synthetic Clustered Dataset", "Upload Custom Vector Dataset",
         "Load Saved Index from Disk"],
        horizontal=True, key="t2_source",
    )

    ivf = bf = None
    summary = None

    if source == "Synthetic Clustered Dataset":
        st.markdown("**Configure synthetic dataset**")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            N = st.slider("N (vectors)", 500, 50_000, 5_000, step=500, key="t2_N")
        with c2:
            dim = st.slider("dim", 2, 256, 16, key="t2_dim")
        with c3:
            n_clusters = st.slider("n_clusters", 4, 20, 8, key="t2_nclusters")
        with c4:
            spread = st.slider("spread", 0.3, 3.0, 1.0, step=0.1, key="t2_spread")
        with c5:
            noise = st.slider("noise", 0.0, 2.0, 0.2, step=0.1, key="t2_noise")
        with c6:
            metric = st.selectbox("metric", ["cosine", "euclidean", "dot"],
                                  key="t2_metric")
        nlist = st.number_input("nlist", min_value=4, max_value=min(128, N),
                                value=min(32, N), step=1, key="t2_nlist")
        if st.button("Build / Rebuild index", key="t2_build_synthetic",
                     width="stretch"):
            vectors = _generate_synthetic(int(N), int(dim), int(n_clusters),
                                          float(spread), float(noise), metric)
            ids = [f"vec_{i}" for i in range(N)]
            with st.spinner("Building IVF + Brute-Force indexes..."):
                ivf = IVFIndex(dim=int(dim), metric=metric, nlist=int(nlist),
                               nprobe=min(8, int(nlist)), random_state=42)
                ivf.add_batch(ids, vectors)
                ivf.build()
                bf = _build_bf_from_ivf(ivf)
            st.session_state.t2_ivf = ivf
            st.session_state.t2_bf = bf
            st.session_state.t2_summary = U.index_summary(ivf)
            st.success(f"Built index: {N} vectors, {dim}D, metric={metric}.")

    elif source == "Upload Custom Vector Dataset":
        st.markdown("**Upload a numeric vector dataset**")
        vec_file = st.file_uploader("Vectors (.npy / .npz / numeric .csv)",
                                    type=["npy", "npz", "csv"], key="t2_vec")
        id_file = st.file_uploader("Optional IDs (.json)", type=["json"],
                                   key="t2_ids")
        metric = st.selectbox("metric", ["cosine", "euclidean", "dot"],
                              key="t2_metric_up")
        nlist = st.number_input("nlist", min_value=4, max_value=1024, value=64,
                                step=1, key="t2_nlist_up")
        if st.button("Build index", key="t2_build_upload", width="stretch"):
            if vec_file is None:
                st.error("Please upload a vector file first.")
            else:
                import tempfile
                suffix = Path(vec_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                    f.write(vec_file.getbuffer())
                    vpath = f.name
                ipath = None
                if id_file is not None:
                    isuffix = Path(id_file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=isuffix) as f:
                        f.write(id_file.getbuffer())
                        ipath = f.name
                try:
                    vectors = U.load_vectors(vpath)
                    n = vectors.shape[0]
                    ids = U.load_ids(ipath, n) if ipath else [f"vec_{i}" for i in range(n)]
                    effective_nlist = min(int(nlist), n)
                    with st.spinner("Building IVF + Brute-Force indexes..."):
                        ivf = IVFIndex(dim=vectors.shape[1], metric=metric,
                                       nlist=effective_nlist,
                                       nprobe=min(8, effective_nlist), random_state=42)
                        ivf.add_batch(ids, vectors)
                        ivf.build()
                        bf = _build_bf_from_ivf(ivf)
                    st.session_state.t2_ivf = ivf
                    st.session_state.t2_bf = bf
                    st.session_state.t2_summary = U.index_summary(ivf)
                    st.success(f"Built index: {n} vectors, {vectors.shape[1]}D.")
                finally:
                    for p in (vpath, ipath):
                        if p:
                            try:
                                Path(p).unlink()
                            except Exception:
                                pass

    else:
        st.markdown("**Load a saved index from disk**")
        default_path = "demo/saved_index"
        path = st.text_input("Index directory", value=default_path, key="t2_path")
        nlist = st.number_input("nlist", min_value=4, max_value=1024, value=64,
                                step=1, key="t2_nlist_load")
        col_load, col_save = st.columns(2)
        with col_load:
            if st.button("Load index", key="t2_build_load", width="stretch"):
                try:
                    ivf = U.load_saved_index(path)
                    with st.spinner("Building Brute-Force ground truth alongside..."):
                        bf = _build_bf_from_ivf(ivf)
                    st.session_state.t2_ivf = ivf
                    st.session_state.t2_bf = bf
                    st.session_state.t2_summary = U.index_summary(ivf)
                    st.success(f"Loaded IVF index from {path}.")
                except Exception as exc:
                    st.error(f"Failed to load index: {exc}")
        with col_save:
            save_name = st.text_input("Save index as", value="my_index", key="t2_save_name")
            if st.button("Save current index to disk", key="t2_save_btn",
                         width="stretch"):
                cur = st.session_state.get("t2_ivf")
                if cur is None:
                    st.error("No index loaded to save.")
                else:
                    info = U.save_index_to_dir(cur, save_name)
                    st.success(f"Saved to {info['path']} ({info['memory_mb']:.2f} MB, "
                               f"{info['n']} vectors). Files: {', '.join(info['files'])}")

    ivf = st.session_state.get("t2_ivf")
    bf = st.session_state.get("t2_bf")
    summary = st.session_state.get("t2_summary")

    if summary:
        st.caption(
            f"Active index: {summary['index_type']} | {summary['n']} vectors | "
            f"{summary['dim']}D | metric={summary['metric']} | "
            f"memory ≈ {summary['memory_mb']:.2f} MB"
        )

    if ivf is None:
        st.info("Build or load an index to begin querying.")
        return

    effective_nlist = min(int(getattr(ivf, "effective_nlist", len(ivf))), len(ivf))

    st.divider()
    st.subheader("2. Universal Query Input")
    qmode = st.radio(
        "Query type",
        ["Raw Vector (JSON / comma-separated)", "Upload Query File",
         "Query by Existing Indexed ID ('Find Similar')", "Random Query Generator",
         "Natural Language Text Query"],
        horizontal=True, key="t2_qmode",
    )

    # ---- Query builders (each writes into st.session_state.t2_query_vec) ----
    if qmode == "Raw Vector (JSON / comma-separated)":
        def _gen_sample():
            rng = np.random.default_rng(7)
            sample = rng.normal(size=ivf.dim).astype(np.float32)
            st.session_state.t2_qtext = "[" + ", ".join(
                f"{v:.4f}" for v in sample) + "]"

        c1, c2 = st.columns([3, 1])
        with c1:
            st.text_area("Query vector", key="t2_qtext", height=90,
                         placeholder='[0.12, -0.05, ...]  or  0.12, -0.05, ...')
        with c2:
            st.write("")
            st.button("Generate sample vector of dim D", key="t2_gen_sample_btn",
                      on_click=_gen_sample, width="stretch")
        qtext = st.session_state.get("t2_qtext", "")
        if qtext.strip():
            try:
                st.session_state.t2_query_vec = U.parse_query_vector(qtext, ivf.dim)
                st.session_state.t2_query_source = "raw vector"
            except ValueError as exc:
                st.error(str(exc))

    elif qmode == "Upload Query File":
        qfile = st.file_uploader("Query file (.npy / .npz / single-row .csv)",
                                 type=["npy", "npz", "csv"], key="t2_qfile")
        if qfile is not None:
            import tempfile
            suffix = Path(qfile.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(qfile.getbuffer())
                qpath = f.name
            try:
                arr = U.load_vectors(qpath)
                if arr.shape[0] != 1:
                    st.error(f"Query file must contain exactly one row, got {arr.shape[0]}.")
                else:
                    st.session_state.t2_query_vec = arr[0]
                    st.session_state.t2_query_source = f"file {qfile.name}"
            finally:
                try:
                    Path(qpath).unlink()
                except Exception:
                    pass

    elif qmode == "Query by Existing Indexed ID ('Find Similar')":
        id_list = [str(v) for v in ivf.store.idx_to_id]
        pick_id = st.selectbox("Pick a vector ID", id_list, key="t2_pick_id")
        sigma = st.slider("Gaussian noise sigma", 0.0, 1.0, 0.0, step=0.05,
                          key="t2_sigma")
        if st.button("Use this vector as query", key="t2_use_id", width="stretch"):
            base = _get_vector_by_id(ivf, pick_id)
            if sigma > 0:
                rng = np.random.default_rng(123)
                base = (base + rng.normal(scale=sigma, size=base.shape)).astype(np.float32)
            st.session_state.t2_query_vec = base
            st.session_state.t2_query_source = f"id={pick_id} (sigma={sigma})"

    elif qmode == "Random Query Generator":
        seed = st.number_input("Seed", min_value=0, value=42, step=1, key="t2_seed")
        if st.button("Generate random query", key="t2_gen_random", width="stretch"):
            rng = np.random.default_rng(int(seed))
            vectors = np.empty((len(ivf), ivf.dim), dtype=np.float32)
            vectors[ivf.packed_indices] = ivf.packed_vectors
            pick = vectors[rng.integers(0, len(vectors))]
            st.session_state.t2_query_vec = pick
            st.session_state.t2_query_source = f"random (seed={seed})"

    else:  # Natural Language Text Query
        st.text_input("Natural language query", key="t2_tq",
                      placeholder="e.g. distributed database transactions")
        available, _ = U.sentence_transformers_available()
        if not available:
            st.warning("``sentence-transformers`` not installed; text queries disabled here.")
        elif st.button("Encode & search", key="t2_encode_tq", width="stretch"):
            tq = st.session_state.get("t2_tq", "").strip()
            if not tq:
                st.error("Please enter a text query.")
            elif ivf.dim != U.SENTENCE_DIM:
                st.error(
                    f"Dimension mismatch: text embeddings are {U.SENTENCE_DIM}D but the "
                    f"active index is {ivf.dim}D. Use a 384D index (e.g. the semantic "
                    f"corpus from Tab 1) for text queries, or switch to a raw-vector query."
                )
            else:
                emb = U.encode_texts([tq])[0]
                st.session_state.t2_query_vec = emb
                st.session_state.t2_query_source = f"text: {tq[:60]}..."

    query = st.session_state.get("t2_query_vec")
    query_source = st.session_state.get("t2_query_source", "")

    st.divider()
    st.subheader("3. Live Output")
    if query is None:
        st.info("Enter or generate a query to see results.")
        return

    query = np.asarray(query, dtype=np.float32).reshape(-1)
    if query.shape[0] != ivf.dim:
        st.error(f"Query dimension {query.shape[0]} != index dimension {ivf.dim}.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        k = st.slider("Top-K (k)", 1, 20, 10, key="t2_k")
    with c2:
        nprobe = st.slider("Live nprobe", 1, effective_nlist,
                           value=min(8, effective_nlist), key="t2_nprobe")
    with c3:
        st.write("")
        run_btn = st.button("Run search", key="t2_run", width="stretch")
    with c4:
        st.write("")
        st.caption(f"Query source: {query_source}")

    if not run_btn:
        st.info("Click **Run search** to execute the query.")
        return

    ivf_results, bf_results, ivf_ms, bf_ms, recall, probe = _search_pair(
        ivf, bf, query, int(k), int(nprobe))
    speedup = bf_ms / ivf_ms if ivf_ms > 0 else float("inf")

    kc1, kc2, kc3, kc4, kc5, kc6 = st.columns(6)
    with kc1:
        _kpi("IVF Latency (ms)", f"{ivf_ms:.2f}")
    with kc2:
        _kpi("Brute-Force Latency (ms)", f"{bf_ms:.2f}")
    with kc3:
        _kpi("Speedup", f"{speedup:.2f}x")
    with kc4:
        _kpi(f"Recall@{k}", f"{recall:.2f}")
    with kc5:
        _kpi("Index Memory (MB)", f"{summary['memory_mb']:.2f}")
    with kc6:
        scanned = probe["total_candidates_scanned"] if probe else 0
        total = probe["index_size"] if probe else 0
        _kpi("Vectors Scanned", f"{scanned} / {total}")

    # Side-by-side Top-K table.
    rows, missed = _results_table(ivf_results, bf_results, int(k))
    bf_rows = [{"Rank": rank, "ID": r.id, "Score": round(r.score, 6)}
               for rank, r in enumerate(bf_results, 1)]
    tc1, tc2 = st.columns(2)
    with tc1:
        st.markdown("### IVF Approximate Top-K")
        st.dataframe(rows, width="stretch", hide_index=True)
    with tc2:
        st.markdown("### Brute-Force Exact Ground Truth")
        st.dataframe(bf_rows, width="stretch", hide_index=True)
    if missed:
        st.warning("Missed by IVF: " + ", ".join(f"#{r} {i}" for r, i in missed))

    # Live nprobe sweep chart.
    st.markdown("### Interactive nprobe Sweep (Recall@K & Latency vs. nprobe)")
    sweep = sorted(set(min(p, effective_nlist)
                       for p in [1, 2, 4, 8, 16, 32, 64, 128]))
    recs, lats = [], []
    for p in sweep:
        _, _, _, _, rrec, _ = _search_pair(ivf, bf, query, int(k), p)
        recs.append(rrec)
        t0 = time.perf_counter()
        ivf.search(query, k=int(k), nprobe=p)
        lats.append((time.perf_counter() - t0) * 1000.0)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=sweep, y=recs, mode="lines+markers",
                             name="Recall@K", line=dict(color="#2563eb", width=3),
                             marker=dict(size=8)), secondary_y=False)
    fig.add_trace(go.Scatter(x=sweep, y=lats, mode="lines+markers",
                             name="Latency (ms)", line=dict(color="#0ea5e9", width=2),
                             marker=dict(size=6)), secondary_y=True)
    fig.add_hline(y=1.0, line_dash="dot", line_color="#94a3b8")
    fig.update_xaxes(title_text="nprobe", type="category",
                     tickvals=sweep, ticktext=[str(s) for s in sweep])
    fig.update_yaxes(title_text="Recall@K", range=[0, 1.05], secondary_y=False)
    fig.update_yaxes(title_text="Latency (ms)", secondary_y=True)
    fig.update_layout(height=420, margin=dict(t=20, b=40, l=60, r=60),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5))
    st.plotly_chart(fig, width="stretch")


def _get_vector_by_id(ivf: IVFIndex, vector_id):
    id_list = [str(v) for v in ivf.store.idx_to_id]
    if vector_id not in id_list:
        raise KeyError(f"ID not found: {vector_id!r}")
    idx = id_list.index(vector_id)
    matches = np.where(ivf.packed_indices == idx)[0]
    if len(matches) == 0:
        raise KeyError(f"ID not found in packed lists: {vector_id!r}")
    return ivf.packed_vectors[int(matches[0])].copy()


# --------------------------------------------------------------------------- #
# Tab 3 — How IVF Works (2D Visual Explainer)
# --------------------------------------------------------------------------- #
def _generate_2d(N, n_clusters, spread, seed=42):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, 2)).astype(np.float32) * 3.0
    base = np.empty((N, 2), dtype=np.float32)
    labels = rng.integers(0, n_clusters, size=N)
    for c in range(n_clusters):
        mask = labels == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        base[mask] = rng.normal(loc=centers[c], scale=spread, size=(cnt, 2)).astype(np.float32)
    return base, labels, centers


def _ivf_cluster_labels(ivf: IVFIndex):
    """Recover per-vector IVF cluster labels from packed CSR layout."""
    n = len(ivf)
    labels = np.empty(n, dtype=np.int32)
    packed_idx = ivf.packed_indices
    offsets = ivf.list_offsets
    for c in range(len(offsets) - 1):
        s, e = int(offsets[c]), int(offsets[c + 1])
        labels[packed_idx[s:e]] = c
    return labels


def render_tab3() -> None:
    st.header("Tab 3 — How IVF Works: Interactive 2D Visual Explainer")
    st.caption("Real IVFIndex + BruteForceIndex on dim=2. Watch how ``nprobe`` "
               "trades recall for speed.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        N = st.slider("N (vectors)", 500, 5000, 1000, step=100, key="t3_N")
    with c2:
        n_clusters = st.slider("n_clusters (data)", 4, 20, 6, key="t3_nclusters")
    with c3:
        spread = st.slider("spread", 0.3, 3.0, 0.8, step=0.1, key="t3_spread")
    with c4:
        nlist = st.slider("nlist (IVF centroids)", 4, 32, 8, key="t3_nlist")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        nprobe = st.slider("nprobe", 1, nlist, min(3, nlist), key="t3_nprobe")
    with c6:
        metric = st.selectbox("metric", ["euclidean", "cosine"], key="t3_metric")
    with c7:
        k = st.slider("k", 1, 20, 8, key="t3_k")
    with c8:
        st.write("")
        st.button("Regenerate data", key="t3_regen", width="stretch")

    # Data lifecycle in session state.
    gen_key = (int(N), int(n_clusters), float(spread), int(nlist), metric)
    if st.session_state.get("t3_gen_key") != gen_key:
        vectors, true_labels, centers = _generate_2d(int(N), int(n_clusters), float(spread))
        ids = [f"p_{i}" for i in range(N)]
        ivf = IVFIndex(dim=2, metric=metric, nlist=int(nlist),
                       nprobe=int(nprobe), random_state=42)
        ivf.add_batch(ids, vectors)
        ivf.build()
        bf = BruteForceIndex(dim=2, metric=metric)
        bf.add_batch(ids, vectors)
        bf.build()
        st.session_state.t3_vectors = vectors
        st.session_state.t3_true_labels = true_labels
        st.session_state.t3_centers = centers
        st.session_state.t3_ivf = ivf
        st.session_state.t3_bf = bf
        st.session_state.t3_gen_key = gen_key

    vectors = st.session_state.t3_vectors
    centers = st.session_state.t3_centers
    ivf = st.session_state.t3_ivf
    bf = st.session_state.t3_bf
    ivf.nprobe = int(nprobe)

    # Query position.
    x_min, x_max = float(vectors[:, 0].min()), float(vectors[:, 0].max())
    y_min, y_max = float(vectors[:, 1].min()), float(vectors[:, 1].max())
    pad_x = max(0.5, (x_max - x_min) * 0.25)
    pad_y = max(0.5, (y_max - y_min) * 0.25)

    qc1, qc2, qc3 = st.columns([2, 2, 1])
    with qc1:
        qx = st.slider("Query x", round(x_min - pad_x, 2), round(x_max + pad_x, 2),
                       round(float(centers[0][0]), 2), step=0.1, key="t3_qx")
    with qc2:
        qy = st.slider("Query y", round(y_min - pad_y, 2), round(y_max + pad_y, 2),
                       round(float(centers[0][1]), 2), step=0.1, key="t3_qy")
    with qc3:
        st.write("")
        st.button("Pick Random Query", key="t3_qrandom", width="stretch",
                  on_click=None)
        st.write("")
        st.button("Pick Boundary Query", key="t3_qboundary", width="stretch")

    if st.session_state.get("t3_qrandom"):
        rng = np.random.default_rng()
        st.session_state.t3_qx = float(rng.uniform(x_min - pad_x, x_max + pad_x))
        st.session_state.t3_qy = float(rng.uniform(y_min - pad_y, y_max + pad_y))
        st.session_state.t3_qrandom = False
        st.rerun()
    if st.session_state.get("t3_qboundary"):
        rng = np.random.default_rng()
        c1, c2 = centers[rng.integers(0, len(centers), size=2)]
        st.session_state.t3_qx = float((c1[0] + c2[0]) / 2)
        st.session_state.t3_qy = float((c1[1] + c2[1]) / 2)
        st.session_state.t3_qboundary = False
        st.rerun()

    query = np.array([st.session_state.t3_qx, st.session_state.t3_qy], dtype=np.float32)

    # Run searches.
    ivf_results = ivf.search(query, k=int(k), nprobe=int(nprobe))
    bf_results = bf.search(query, k=int(k))
    ivf_ids = {r.id for r in ivf_results}
    bf_ids = [r.id for r in bf_results]
    recall = U.recall_at_k([r.id for r in ivf_results], bf_ids, int(k))

    # IVF cluster labels per vector + probed set.
    labels = _ivf_cluster_labels(ivf)
    probe_info = U.inspect_ivf_probe(ivf, query, int(nprobe))
    probed_centroids = {c["centroid_id"] for c in probe_info["probed_centroids"]}

    # Build figure.
    fig = go.Figure()

    # Skipped clusters: muted gray.
    skipped_mask = np.array([int(l) not in probed_centroids for l in labels])
    if np.any(skipped_mask):
        fig.add_trace(go.Scatter(
            x=vectors[skipped_mask, 0], y=vectors[skipped_mask, 1],
            mode="markers", name="Skipped clusters",
            marker=dict(color="#cbd5e1", size=6, opacity=0.5),
            hoverinfo="skip",
        ))

    # Probed clusters: colored by cluster id.
    probed_mask = ~skipped_mask
    if np.any(probed_mask):
        fig.add_trace(go.Scatter(
            x=vectors[probed_mask, 0], y=vectors[probed_mask, 1],
            mode="markers", name="Probed clusters",
            marker=dict(color=labels[probed_mask], size=7,
                        colorscale="Turbo", showscale=True, line=dict(width=0.3, color="#fff")),
            hovertemplate="cluster %{marker.color}<br>(%{x:.2f}, %{y:.2f})<extra></extra>",
        ))

    # Centroids.
    cxs, cys = ivf.centroids[:, 0], ivf.centroids[:, 1]
    is_probed = np.array([int(i) in probed_centroids for i in range(len(cxs))])
    fig.add_trace(go.Scatter(
        x=cxs[~is_probed], y=cys[~is_probed],
        mode="markers", name="Centroids (unprobed)",
        marker=dict(symbol="square", size=10, color="#94a3b8", line=dict(width=1, color="#475569")),
    ))
    fig.add_trace(go.Scatter(
        x=cxs[is_probed], y=cys[is_probed],
        mode="markers", name="Centroids (probed)",
        marker=dict(symbol="square", size=16, color="#f59e0b", line=dict(width=2, color="#b45309")),
    ))

    # Query vector.
    fig.add_trace(go.Scatter(
        x=[query[0]], y=[query[1]],
        mode="markers", name="Query",
        marker=dict(symbol="star", size=20, color="#ef4444", line=dict(width=2, color="#7f1d1d")),
    ))

    # IVF Top-K hits: rings (large open circles).
    hit_points = []
    id_to_row = {str(v): i for i, v in enumerate(ivf.store.idx_to_id)}
    for r in ivf_results:
        row = id_to_row.get(r.id)
        if row is not None:
            hit_points.append(vectors[row])
    if hit_points:
        hp = np.array(hit_points)
        fig.add_trace(go.Scatter(
            x=hp[:, 0], y=hp[:, 1],
            mode="markers", name="IVF Top-K hits",
            marker=dict(symbol="circle-open", size=22, color="#22c55e",
                        line=dict(width=3, color="#16a34a")),
        ))

    # Missed BF Top-K neighbors: red diamonds.
    missed = [rid for rid in bf_ids if rid not in ivf_ids]
    miss_points = []
    for rid in missed:
        row = id_to_row.get(rid)
        if row is not None:
            miss_points.append(vectors[row])
    if miss_points:
        mp = np.array(miss_points)
        fig.add_trace(go.Scatter(
            x=mp[:, 0], y=mp[:, 1],
            mode="markers", name="Missed by IVF (BF neighbor)",
            marker=dict(symbol="diamond", size=14, color="#ef4444", line=dict(width=2, color="#7f1d1d")),
        ))

    fig.update_xaxes(title_text="x", scaleanchor="y", scaleratio=1)
    fig.update_yaxes(title_text="y")
    fig.update_layout(
        height=620,
        margin=dict(t=30, b=40, l=40, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.5),
    )
    st.plotly_chart(fig, width="stretch")

    scanned = probe_info["total_candidates_scanned"]
    total = probe_info["index_size"]
    pct = probe_info["percent_scanned"]
    st.markdown(
        f"**Readout:** Probed **{probe_info['probe_count']} of {probe_info['effective_nlist']}** "
        f"clusters → scanned **{scanned} of {total}** vectors (**{pct:.1f}% of index**) → "
        f"**Recall@{k} = {recall:.2f}** "
        f"({'exact' if recall >= 1.0 - 1e-6 else 'approximate'}). "
        "Move the ``nprobe`` slider to watch missed red neighbors turn into found green hits."
    )


# --------------------------------------------------------------------------- #
# Tab 4 — Benchmarks & Engine Telemetry
# --------------------------------------------------------------------------- #
def _load_results() -> tuple:
    csv_path = Path("benchmarks/results/results.csv")
    if not csv_path.exists():
        return None
    import pandas as pd
    df = pd.read_csv(csv_path)
    return df


def render_tab4() -> None:
    st.header("Tab 4 — Benchmarks & Engine Telemetry")
    st.caption("Reconstructed from ``benchmarks/results/results.csv`` (run "
               "``benchmarks/run_benchmarks.py`` or ``python -m vectorforge.cli benchmark``).")

    df = _load_results()
    if df is None:
        st.info(
            "No ``benchmarks/results/results.csv`` found. Generate it with:\n"
            "```bash\npython benchmarks/run_benchmarks.py\n```\n"
            "or ``python -m vectorforge.cli benchmark``."
        )
        with st.expander("Static benchmark plots (benchmarks/plots/)", expanded=False):
            _plot_gallery()
        return

    import pandas as pd

    # Filters.
    datasets = sorted(df["dataset"].dropna().unique().tolist())
    metrics = sorted(df["metric"].dropna().unique().tolist())
    f1, f2 = st.columns(2)
    with f1:
        sel_datasets = st.multiselect("Dataset", datasets, default=datasets, key="t4_ds")
    with f2:
        sel_metrics = st.multiselect("Metric", metrics, default=metrics, key="t4_metric")

    fdf = df[df["dataset"].isin(sel_datasets) & df["metric"].isin(sel_metrics)].copy()
    if fdf.empty:
        st.warning("No benchmark rows match the selected filters.")
        return

    ivf_rows = fdf[fdf["index"] == "ivf"].copy()
    bf_rows = fdf[fdf["index"] == "bruteforce"].copy()

    # Chart 1: Recall@10 vs Mean Latency across nlist curves + BF reference.
    st.markdown("### 1. Recall@10 vs. Mean Latency (ms)")
    fig1 = go.Figure()
    if not ivf_rows.empty:
        for nl in sorted(ivf_rows["nlist"].dropna().unique()):
            sub = ivf_rows[ivf_rows["nlist"] == nl].sort_values("mean_latency_ms")
            fig1.add_trace(go.Scatter(
                x=sub["mean_latency_ms"], y=sub["recall_at_k"],
                mode="lines+markers", name=f"nlist={int(nl)}",
                marker=dict(size=8),
            ))
    if not bf_rows.empty:
        bf = bf_rows.iloc[0]
        fig1.add_trace(go.Scatter(
            x=[bf["mean_latency_ms"]], y=[bf["recall_at_k"]],
            mode="markers", name="Brute-Force (exact)",
            marker=dict(symbol="star", size=14, color="#ef4444"),
        ))
        fig1.add_vline(x=bf["mean_latency_ms"], line_dash="dot",
                       line_color="#94a3b8", annotation_text="BF latency",
                       annotation_position="top left")
    fig1.update_xaxes(title_text="Mean Latency (ms)")
    fig1.update_yaxes(title_text="Recall@10", range=[0, 1.05])
    fig1.update_layout(height=420,
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5))
    st.plotly_chart(fig1, width="stretch")

    # Chart 2: Recall@10 vs Speedup.
    st.markdown("### 2. Recall@10 vs. Speedup over Brute Force")
    fig2 = go.Figure()
    if not ivf_rows.empty:
        fig2.add_trace(go.Scatter(
            x=ivf_rows["speedup"], y=ivf_rows["recall_at_k"],
            mode="markers", text=ivf_rows.apply(
                lambda r: f"{r['dataset']} nlist={r['nlist']} np={r['nprobe']}", axis=1),
            hovertemplate="%{text}<br>Speedup: %{x:.2f}x<br>Recall@10: %{y:.3f}<extra></extra>",
            marker=dict(size=10, color="#2563eb"),
        ))
    fig2.update_xaxes(title_text="Speedup vs Brute Force (x)")
    fig2.update_yaxes(title_text="Recall@10", range=[0, 1.05])
    fig2.update_layout(height=420)
    st.plotly_chart(fig2, width="stretch")

    # Chart 3: Scaling latency (1K/10K/100K) BF vs best IVF at >=0.90 recall.
    st.markdown("### 3. Scaling Latency: Brute Force vs. best IVF (recall >= 0.90)")
    scale_rows = []
    for ds in sorted(fdf["dataset"].unique()):
        sub = fdf[fdf["dataset"] == ds]
        bf_sub = sub[sub["index"] == "bruteforce"]
        bf_lat = float(bf_sub["mean_latency_ms"].iloc[0]) if not bf_sub.empty else None
        cand = sub[(sub["index"] == "ivf") & (sub["recall_at_k"] >= 0.90)]
        ivf_lat = float(cand.loc[cand["speedup"].idxmax(), "mean_latency_ms"]) if not cand.empty else None
        scale_rows.append({"dataset": ds, "Brute-Force (ms)": bf_lat,
                           "Best IVF @>=0.90 recall (ms)": ivf_lat})
    sdf = pd.DataFrame(scale_rows)
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=sdf["dataset"], y=sdf["Brute-Force (ms)"], name="Brute-Force",
                          marker_color="#ef4444"))
    fig3.add_trace(go.Bar(x=sdf["dataset"], y=sdf["Best IVF @>=0.90 recall (ms)"],
                          name="Best IVF (>=0.90 recall)", marker_color="#2563eb"))
    fig3.update_xaxes(title_text="Dataset")
    fig3.update_yaxes(title_text="Mean Latency (ms)")
    fig3.update_layout(barmode="group", height=420)
    st.plotly_chart(fig3, width="stretch")

    # Chart 4: Memory & Build Time.
    st.markdown("### 4. Memory Usage (MB) & Build Time (s)")
    mdf = ivf_rows.groupby("dataset").agg(
        memory=("memory_mb", "mean"), build=("build_time_s", "mean")).reset_index()
    bf_mem = float(bf_rows["memory_mb"].iloc[0]) if not bf_rows.empty else None
    bf_build = float(bf_rows["build_time_s"].iloc[0]) if not bf_rows.empty else None
    fig4 = make_subplots(rows=1, cols=2, subplot_titles=("Memory (MB)", "Build Time (s)"))
    fig4.add_trace(go.Bar(x=mdf["dataset"], y=mdf["memory"], name="IVF memory",
                          marker_color="#2563eb"), row=1, col=1)
    if bf_mem is not None:
        fig4.add_trace(go.Bar(x=mdf["dataset"], y=[bf_mem] * len(mdf),
                              name="Brute-Force memory", marker_color="#ef4444"), row=1, col=1)
    fig4.add_trace(go.Bar(x=mdf["dataset"], y=mdf["build"], name="IVF build",
                          marker_color="#0ea5e9"), row=1, col=2)
    if bf_build is not None:
        fig4.add_trace(go.Bar(x=mdf["dataset"], y=[bf_build] * len(mdf),
                              name="Brute-Force build", marker_color="#ef4444"), row=1, col=2)
    fig4.update_layout(height=420, showlegend=False)
    st.plotly_chart(fig4, width="stretch")

    st.caption(
        "Honest accounting: reported memory measures core NumPy index arrays only "
        "(decimal bytes / 1e6). IVF stores packed vectors plus centroids and CSR "
        "offsets, so it is typically *slightly higher* than Brute-Force (raw vectors "
        "plus a 1-D norms array). Python ID dicts/strings and OS runtime overhead are "
        "excluded and are essentially identical for both indexes."
    )

    with st.expander("Raw benchmark data & download", expanded=False):
        st.dataframe(fdf, width="stretch", hide_index=True)
        csv_bytes = fdf.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered CSV", data=csv_bytes,
                           file_name="vectorforge_benchmarks_filtered.csv",
                           mime="text/csv", width="stretch")

    with st.expander("Static benchmark plots (benchmarks/plots/)", expanded=False):
        _plot_gallery()


def _plot_gallery() -> None:
    plots_dir = Path("benchmarks/plots")
    if not plots_dir.exists():
        st.info("No ``benchmarks/plots/`` directory found.")
        return
    pngs = sorted(plots_dir.glob("*.png"))
    if not pngs:
        st.info("No PNG plots found in ``benchmarks/plots/``.")
        return
    cols = st.columns(min(2, len(pngs)))
    for i, p in enumerate(pngs):
        with cols[i % len(cols)]:
            st.image(str(p), caption=p.name, width="stretch")


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab1, tab2, tab3, tab4 = st.tabs([
    "🔤 Semantic Text & Document Search",
    "🌐 Universal Query Playground",
    "🧩 How IVF Works (2D)",
    "📊 Benchmarks & Telemetry",
])

with tab1:
    render_tab1()
with tab2:
    render_tab2()
with tab3:
    render_tab3()
with tab4:
    render_tab4()
