import html
import os
import time
import streamlit as st
from dotenv import load_dotenv

from ingestion.metadata import format_page_span

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

st.set_page_config(
    page_title="FinRAG · Financial Filing Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .finrag-hero {
        padding: 1.15rem 1.4rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(59, 130, 246, 0.10));
        border: 1px solid rgba(148, 163, 184, 0.22);
        margin-bottom: 1.1rem;
    }
    .finrag-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .finrag-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.92rem;
        opacity: 0.82;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.7rem;
    }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
        background: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.15);
        border-color: rgba(16, 185, 129, 0.4);
        color: #10b981;
    }
    .pill-amber {
        background: rgba(245, 158, 11, 0.15);
        border-color: rgba(245, 158, 11, 0.4);
        color: #f59e0b;
    }
    .answer-card {
        padding: 1.25rem 1.35rem;
        border-radius: 12px;
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-top: 0.4rem;
    }
    .calc-card {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        background: rgba(59, 130, 246, 0.10);
        border-left: 4px solid #3b82f6;
        margin-top: 0.75rem;
        font-size: 0.92rem;
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.55rem 0.85rem;
        border-radius: 8px;
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 0.5rem;
        font-size: 0.86rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
    }
</style>
"""

INDEX_PROFILES = {
    "bge-base-en-v1.5 (Recommended · 420 MB)": ("BAAI/bge-base-en-v1.5", "./qdrant_indexes/bge_base_en_v1_5"),
    "bge-large-en-v1.5 (1.34 GB)": ("BAAI/bge-large-en-v1.5", "./qdrant_indexes/bge_large_en_v1_5"),
    "bge-small-en-v1.5 (Ultra-Fast · 130 MB)": ("BAAI/bge-small-en-v1.5", "./qdrant_indexes/bge_small_en_v1_5"),
    "bge-m3 (Multilingual Heavy · 2.27 GB)": ("BAAI/bge-m3", "./qdrant_indexes/bge_m3"),
}

RERANKER_MODES = [
    "Auto (Cohere v3.5 → BGE v2-m3 fallback)",
    "Off (Hybrid RRF only · ~0.3s)",
    "Local BGE-Reranker-v2-m3 (Heavy CPU)",
]

SAMPLE_QUERIES = [
    "What was HDFC Bank's net profit and asset quality (GNPA/NNPA) in Q3 FY26?",
    "Compare HDFC Bank and ICICI Bank capital adequacy ratio in Q3 FY26 and calculate the difference.",
    "What were Reliance Industries' Jio and Retail EBITDA highlights in Q3 FY26?",
    "What did ICICI Bank management say about deposit growth and NIM outlook in Q3 FY26?",
    "What is HDFC Bank's projected Net Interest Margin guidance for FY30?",
]


@st.cache_resource
def _retriever_holder() -> dict:
    return {"key": None, "retriever": None}


def get_retriever(profile_label: str):
    from retrieval.pipeline import FinRAGRetriever

    model_id, qdrant_path = INDEX_PROFILES[profile_label]
    holder = _retriever_holder()

    if holder["key"] != profile_label or holder["retriever"] is None:
        old = holder["retriever"]
        if old is not None:
            try:
                old.store.client.close()
            except Exception:
                pass
        with st.spinner(f"Loading {model_id} & Qdrant index..."):
            holder["retriever"] = FinRAGRetriever(
                qdrant_path=qdrant_path,
                embedding_model=model_id,
                use_reranker=False,
            )
            holder["key"] = profile_label

    return holder["retriever"]


def get_reranker(mode: str):
    if mode.startswith("Off"):
        return None
    from retrieval.reranker import SmartReranker

    prefer_cohere = mode.startswith("Auto")
    cache_key = f"reranker_{'auto' if prefer_cohere else 'local'}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = SmartReranker(prefer_cohere=prefer_cohere)
    return st.session_state[cache_key]


def _format_calc_card_html(calc: dict) -> str:
    label = html.escape(str(calc.get("label", "")))
    expr = html.escape(str(calc.get("expression", "")))
    val = html.escape(str(calc.get("value", "")))
    return f'<div class="calc-card">🧮 <b>{label}:</b> <code>{expr}</code> = <b>{val}</b></div>'


def _format_citation_pills_html(citations: list[str]) -> str:
    pills = "".join(
        f'<span class="pill">📄 {html.escape(str(c).strip("[]"))}</span>'
        for c in citations
    )
    return f'<div class="pill-row">{pills}</div>'


def _format_source_header_html(idx: int, meta: dict, page_span: str, score_txt: str) -> str:
    company = html.escape(str(meta.get("company", "")))
    source_file = html.escape(str(meta.get("source_file", "")))
    safe_span = html.escape(str(page_span))
    fy = html.escape(str(meta.get("fiscal_year", "")))
    quarter = html.escape(str(meta.get("quarter") or ""))
    doc_type = html.escape(str(meta.get("doc_type", "")))
    safe_score = html.escape(str(score_txt))
    return (
        f'<div class="source-header">'
        f"<span><b>[{idx}] {company}</b> · {source_file} ({safe_span})</span>"
        f"<span>{fy} {quarter} · {doc_type} · <b>{safe_score}</b></span>"
        f"</div>"
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### ⚙️ Engine Profile")
        profile_label = st.selectbox("Embedding & Index", list(INDEX_PROFILES.keys()), index=0)
        rerank_mode = st.selectbox("Reranker", RERANKER_MODES, index=0)

        cohere_ready = bool(os.getenv("COHERE_API_KEY"))
        if rerank_mode.startswith("Auto"):
            if cohere_ready:
                st.caption("🟢 `COHERE_API_KEY` detected — using Cohere `rerank-v3.5` (~0.3s)")
            else:
                st.caption("🟡 No `COHERE_API_KEY` — using local `bge-reranker-v2-m3` fallback")

        with st.expander("🎛️ Retrieval Tuning", expanded=False):
            top_k = st.slider("Candidate Pool (top_k)", 5, 30, 15, step=5)
            top_n = st.slider("Parents per Sub-Query (top_n)", 1, 6, 4)
            max_rewrites = st.slider("Max CRAG Rewrites", 0, 2, 1)
            use_cache = st.toggle("Enable Query Cache (24h TTL)", value=True)
            if st.button("🗑️ Clear Query Cache", use_container_width=True):
                from crag.cache import QueryCache
                cleared = QueryCache().clear()
                st.toast(f"Cleared {cleared} cached query entries.")

        st.divider()
        st.markdown("### 💡 Quick Prompts")
        for idx, sample in enumerate(SAMPLE_QUERIES):
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state["query_input"] = sample

    retriever = get_retriever(profile_label)
    retriever.reranker = get_reranker(rerank_mode)

    chunk_count = retriever.store.client.count(retriever.store.collection_name).count
    parent_count = len(retriever.parent_store)
    model_short = INDEX_PROFILES[profile_label][0].split("/")[-1]

    st.markdown(
        f"""
        <div class="finrag-hero">
            <h1>📊 FinRAG · Corporate Filing Analyst</h1>
            <p>Hybrid Dense + BM25 Search · Table-Aware Parent Expansion · CRAG Self-Correction · Deterministic Python Math</p>
            <div class="pill-row">
                <span class="pill pill-green">{chunk_count} Child Chunks · {parent_count} Parents</span>
                <span class="pill">Embed: {html.escape(str(model_short))}</span>
                <span class="pill">LLMs: GPT OSS 20B + 120B</span>
                <span class="pill">Filings: HDFCBANK · ICICIBANK · RELIANCE</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_in, col_btn = st.columns([5, 1.1], vertical_alignment="bottom")
    with col_in:
        query = st.text_input(
            "Ask a financial question",
            key="query_input",
            placeholder="e.g., Compare HDFC Bank and ICICI Bank capital adequacy ratio in Q3 FY26...",
            label_visibility="collapsed",
        )
    with col_btn:
        run_clicked = st.button("Analyze →", type="primary", use_container_width=True)

    if run_clicked:
        if not query.strip():
            st.warning("Please enter a financial question first.")
        else:
            from crag.pipeline import FinCRAGPipeline

            pipeline = FinCRAGPipeline(
                retriever=retriever,
                max_rewrites=max_rewrites,
                top_k_candidates=top_k,
                top_n_per_subquery=top_n,
            )
            with st.spinner("Running Router → Hybrid Search → Rerank → CRAG Grader → Generator..."):
                t0 = time.time()
                resp = pipeline.run(query.strip(), use_cache=use_cache)
                elapsed = round(time.time() - t0, 2)
            st.session_state["last_run"] = {"resp": resp, "elapsed": elapsed}

    last_run = st.session_state.get("last_run")
    if not last_run:
        return

    resp = last_run["resp"]
    elapsed = last_run["elapsed"]
    reranker_used = next(
        (c.get("reranker_used") for c in resp.verified_chunks if c.get("reranker_used")),
        "hybrid_rrf",
    )

    tel = resp.telemetry or {}
    tok = tel.get("tokens", {})
    status_label = "Refused (Safe)" if resp.refused else ("⚡ Cached" if resp.cache_hit else "Grounded")
    tok_label = (
        f"0 (saved {tok.get('saved_tokens', 0):,})"
        if resp.cache_hit
        else f"{tok.get('total_tokens', 0):,}"
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Guardrail Status", status_label)
    m2.metric("Sub-Queries", len(resp.sub_queries))
    m3.metric("CRAG Retries", resp.retries_used)
    m4.metric("Total Tokens", tok_label)
    m5.metric("Latency", f"{tel.get('total_ms', elapsed * 1000):.0f}ms" if resp.cache_hit else f"{elapsed}s")

    tab_ans, tab_src, tab_trace = st.tabs(
        [
            "📊 Executive Answer",
            f"📚 Verified Sources ({len(resp.verified_chunks)})",
            "🧠 CRAG Trace",
        ]
    )

    with tab_ans:
        st.markdown('<div class="answer-card">', unsafe_allow_html=True)
        if resp.refused:
            st.warning(resp.answer)
        else:
            st.markdown(resp.answer)
        st.markdown("</div>", unsafe_allow_html=True)

        if resp.calculations:
            for calc in resp.calculations:
                if "value" in calc:
                    st.markdown(_format_calc_card_html(calc), unsafe_allow_html=True)
                else:
                    st.error(f"{calc['label']}: `{calc['expression']}` → {calc.get('error')}")

        if resp.citations:
            st.markdown(_format_citation_pills_html(resp.citations), unsafe_allow_html=True)

    with tab_src:
        if not resp.verified_chunks:
            st.info("No chunks passed the CRAG relevance grader for this query.")
        for idx, chunk in enumerate(resp.verified_chunks, start=1):
            meta = chunk.get("metadata", chunk)
            score_txt = (
                f"Rerank: {chunk['rerank_score']:.3f}"
                if "rerank_score" in chunk
                else f"RRF: {chunk.get('rrf_score', 0.0):.4f}"
            )
            page_span = format_page_span(meta.get("page_num", "?"), meta.get("page_end"))
            st.markdown(
                _format_source_header_html(idx, meta, page_span, score_txt),
                unsafe_allow_html=True,
            )
            with st.expander("View retrieved table / parent context", expanded=(idx == 1)):
                st.markdown(chunk.get("text", ""))

    with tab_trace:
        st.caption(f"Active Reranker Backend: `{reranker_used}`")
        st.markdown("#### 🔀 Router Decomposition & Filters")
        for idx, sq in enumerate(resp.sub_queries, start=1):
            st.markdown(
                f"**Sub-Query {idx}:** `{sq.search_query}`  \n"
                f"Filters → `company={sq.company}` · `fiscal_year={sq.fiscal_year}` · "
                f"`quarter={sq.quarter}` · `doc_type={sq.doc_type}`"
            )

        stages_ms = tel.get("stages_ms", {})
        if stages_ms:
            st.divider()
            st.markdown("#### ⏱️ Per-Stage Latency")
            total_stage_ms = max(1.0, sum(stages_ms.values()))
            for stage_name, ms_val in stages_ms.items():
                col_s, col_bar, col_ms = st.columns([1.4, 3.2, 1.0])
                col_s.markdown(f"**{stage_name.replace('_', ' ').title()}**")
                col_bar.progress(min(1.0, ms_val / total_stage_ms))
                col_ms.markdown(f"`{ms_val:.0f} ms`")

        by_model = tok.get("by_model", {})
        if by_model:
            st.divider()
            st.markdown("#### 🪙 Token Usage by Model")
            rows = [
                {
                    "Model": model_name,
                    "Calls": stats["calls"],
                    "Prompt Tokens": stats["prompt_tokens"],
                    "Completion Tokens": stats["completion_tokens"],
                    "Total Tokens": stats["total_tokens"],
                }
                for model_name, stats in by_model.items()
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

            llm_calls = tel.get("llm_calls", [])
            if llm_calls:
                with st.expander("Detailed LLM Call Log", expanded=False):
                    st.dataframe(llm_calls, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
