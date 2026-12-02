import time
import streamlit as st

from crag.pipeline import FinCRAGPipeline
from retrieval.pipeline import FinRAGRetriever
from retrieval.reranker import CrossEncoderReranker

st.set_page_config(
    page_title="FinRAG — Corrective Financial Analyst",
    page_icon="📊",
    layout="wide",
)

SAMPLE_QUERIES = [
    "What was HDFC Bank's net profit and asset quality (GNPA/NNPA) in Q3 FY26?",
    "Compare HDFC Bank and ICICI Bank capital adequacy ratio in Q3 FY26 and calculate the difference.",
    "What were Reliance Industries' Jio and Retail EBITDA highlights in Q3 FY26?",
    "What did ICICI Bank management say about deposit growth and NIM outlook in Q3 FY26?",
    "What is HDFC Bank's projected Net Interest Margin guidance for FY30?",
]


@st.cache_resource(show_spinner="Loading FinRAG index & BGE-M3 embedder...")
def load_retriever() -> FinRAGRetriever:
    # Keep a single QdrantClient instance cached across reruns to avoid file locks.
    return FinRAGRetriever(use_reranker=False)


@st.cache_resource(show_spinner="Loading Cross-Encoder Reranker...")
def load_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()


def main() -> None:
    st.title("📊 FinRAG — Corrective & Hybrid Financial Analyst")
    st.caption(
        "Hybrid Search (`bge-m3` + `BM25`) · Parent-Document Expansion · "
        "CRAG Self-Correction (`GPT OSS 20B + 120B`) · AST Python Calculator"
    )

    retriever = load_retriever()
    chunk_count = retriever.store.client.count(retriever.store.collection_name).count
    parent_count = len(retriever.parent_store)

    with st.sidebar:
        st.header("⚙️ Pipeline Settings")
        st.success(f"Indexed: **{chunk_count}** chunks · **{parent_count}** parents")

        use_reranker = st.toggle(
            "Enable Cross-Encoder Reranker",
            value=False,
            help="Uses BAAI/bge-reranker-v2-m3. Higher precision, ~20-60s slower on CPU.",
        )
        top_k = st.slider(
            "Candidate Pool (top_k)",
            min_value=5,
            max_value=30,
            value=10 if use_reranker else 20,
            step=5,
        )
        top_n = st.slider(
            "Parents per Sub-Query (top_n)",
            min_value=1,
            max_value=5,
            value=3,
        )
        max_rewrites = st.slider(
            "Max CRAG Rewrites",
            min_value=0,
            max_value=2,
            value=1,
        )

        st.divider()
        st.subheader("💡 Quick Sample Queries")
        for idx, sample in enumerate(SAMPLE_QUERIES):
            if st.button(sample[:58] + "...", key=f"sample_{idx}", use_container_width=True):
                st.session_state["query_input"] = sample

    if use_reranker:
        retriever.reranker = load_reranker()
    else:
        retriever.reranker = None

    query = st.text_area(
        "Ask a question across HDFC Bank, ICICI Bank & Reliance Industries filings (FY25–FY26):",
        key="query_input",
        height=90,
        placeholder="e.g. Compare HDFC Bank and ICICI Bank NIM in Q3 FY26 and calculate the difference.",
    )

    run_clicked = st.button("🚀 Analyze Filings", type="primary")

    if run_clicked:
        if not query.strip():
            st.warning("Please enter a financial question.")
            return

        pipeline = FinCRAGPipeline(
            retriever=retriever,
            max_rewrites=max_rewrites,
            top_k_candidates=top_k,
            top_n_per_subquery=top_n,
        )

        with st.spinner("Running Router → Hybrid Retrieval → CRAG Grader → Grounded Generator..."):
            t0 = time.time()
            resp = pipeline.run(query.strip())
            elapsed = round(time.time() - t0, 2)

        # Status Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Status", "Refused (Safe)" if resp.refused else "Grounded Answer")
        col2.metric("Sub-Queries", len(resp.sub_queries))
        col3.metric("CRAG Retries", resp.retries_used)
        col4.metric("Latency", f"{elapsed}s")

        left_col, right_col = st.columns([1.3, 1.0], gap="large")

        with left_col:
            st.subheader("📝 Executive Answer")
            if resp.refused:
                st.warning(resp.answer)
            else:
                st.markdown(resp.answer)

            if resp.citations:
                st.caption("**Citations:** " + " · ".join(f"`{c}`" for c in resp.citations))

            if resp.calculations:
                st.subheader("🧮 Deterministic Python Calculator")
                for calc in resp.calculations:
                    if "value" in calc:
                        st.info(f"**{calc['label']}:** `{calc['expression']}` = **{calc['value']}**")
                    else:
                        st.error(f"**{calc['label']}:** `{calc['expression']}` → {calc.get('error')}")

        with right_col:
            st.subheader("🔍 Pipeline Trace & Sources")

            with st.expander("1. Query Router & Metadata Filters (GPT OSS 20B)", expanded=True):
                for idx, sq in enumerate(resp.sub_queries, start=1):
                    st.markdown(
                        f"**Sub-Query {idx}:** `{sq.search_query}`  \n"
                        f"Filters → `company={sq.company}` · `year={sq.fiscal_year}` · "
                        f"`quarter={sq.quarter}` · `doc_type={sq.doc_type}`"
                    )

            with st.expander(f"2. CRAG-Verified Contexts ({len(resp.verified_chunks)})", expanded=True):
                if not resp.verified_chunks:
                    st.write("No relevant chunks passed the CRAG relevance grader.")
                for idx, chunk in enumerate(resp.verified_chunks, start=1):
                    meta = chunk.get("metadata", chunk)
                    score_txt = (
                        f"rerank={chunk['rerank_score']:.3f}"
                        if "rerank_score" in chunk
                        else f"rrf={chunk.get('rrf_score', 0.0):.4f}"
                    )
                    title = (
                        f"[{idx}] {meta.get('company', '')} · {meta.get('source_file', '')} "
                        f"(Pg {meta.get('page_num', '?')}) · {score_txt}"
                    )
                    with st.expander(title, expanded=(idx == 1)):
                        st.caption(
                            f"Period: {meta.get('fiscal_year')} {meta.get('quarter') or ''} | "
                            f"Type: {meta.get('doc_type')} | "
                            f"Grader: {chunk.get('grade_reason', 'N/A')}"
                        )
                        st.markdown(chunk.get("text", ""))


if __name__ == "__main__":
    main()
