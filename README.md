# FinRAG 📊
**Corrective & Hybrid Financial RAG System**

FinRAG is a modular, production-grade Retrieval-Augmented Generation (RAG) pipeline built over messy, real-world corporate financial filings (NSE/BSE Quarterly Results, Investor Presentations & Earnings Call Transcripts).

It upgrades standard RAG with **layout-aware table parsing (`Docling`)**, **metadata-filtered hybrid search (`Qdrant` + `BM25`)**, **cross-encoder reranking (`bge-reranker-v2-m3`)**, **Corrective RAG (CRAG) self-correction**, a **Python AST sandbox calculator** for zero math hallucination, and **dual quantitative evaluation (IR metrics + RAGAS)**.

---

## System Architecture

```text
Financial PDFs (Quarterly Results + Presentations + Earnings Transcripts)
         │
         ▼
  Layout-Aware Parsing (Docling → Markdown Tables + Text)
         │
         ▼
  Parent-Document Chunking + Rich Metadata
  (company · fiscal_year · quarter · doc_type · page_num)
         │
         ▼
  Qdrant Vector Store (bge-m3 Dense + BM25 Sparse)
         │
         ▼
  Query Router & Decomposer (GPT OSS 20B · Metadata Filters + Sub-Queries)
         │
         ▼
  Hybrid Retrieval (Top-25) ──► Cross-Encoder Reranker (Top-5)
         │
         ▼
  CRAG Relevance Grader (GPT OSS 20B)
    ├── Relevant ──► Grounded Generation (GPT OSS 120B) + Python Calculator
    └── Low Score ─► Query Rewrite & Re-retrieve (or Refuse)
         │
         ▼
  Strict Inline Citations ([HDFCBANK_Q3FY26_Presentation.pdf | Pg 14])
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Corpus** | 10 Official NSE Filings (`HDFCBANK`, `ICICIBANK`, `RELIANCE`) — 351 pages |
| **Parsing** | `Docling` (layout-aware PDF & table extraction) |
| **Embeddings** | `BAAI/bge-m3` (1024-dim, L2-normalized) |
| **Vector DB** | `Qdrant` (Hybrid Dense + BM25 Sparse + Metadata Filtering) |
| **Reranker** | `BAAI/bge-reranker-v2-m3` (Cross-Encoder) |
| **LLMs (Split Tier)** | `GPT OSS 20B` (Routing, CRAG Grading, Rewrite) + `GPT OSS 120B` (Generation) via Groq |
| **Evaluation** | IR Ablation (`Recall@k`, `MRR`, `NDCG@10`) + `RAGAS` |

---

## Project Structure

```text
FinRAG/
├── data/
│   ├── raw/            # Raw NSE PDFs (gitignored)
│   └── processed/      # Parsed Markdown, BM25 vocab & parent store (gitignored)
├── ingestion/          # Docling PDF/table parsing, manifest & hierarchical chunking
├── retrieval/          # Qdrant indexing, hybrid search & BGE cross-encoder reranking
├── crag/               # Query decomposition, relevance grading, rewrite & generation
├── tools/              # Safe AST Python calculator for financial ratios & YoY math
├── api/                # FastAPI REST backend (/health, /query)
├── evals/              # Golden dataset builder, IR ablation & RAGAS benchmarks
├── notebooks/          # Kaggle T4 x2 notebook for GPU Docling parsing & indexing
├── app.py              # Split-screen Streamlit UI with live CRAG trace & citations
├── main.py             # CLI entrypoint (ingest, ingest-manifest, query, eval)
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Quickstart (Local App & API)

```powershell
# 1. Interactive Split-Screen UI
streamlit run app.py

# 2. FastAPI Backend (optional REST API)
uvicorn api.server:app --reload
```

---

## Evaluation (Planned Benchmarks)

- **Retrieval**: `Recall@5`, `Recall@10`, `MRR`, `NDCG@10` across Direct, Indirect, and Multi-Hop Comparison queries.
- **Generation (RAGAS & Guardrails)**: `Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`, `Citation Coverage`, and `Refusal Accuracy`.
