# FinRAG 📊
**Corrective & Hybrid Financial RAG System**

FinRAG is a modular, production-grade Retrieval-Augmented Generation (RAG) pipeline built over messy, real-world corporate financial filings (NSE/BSE Annual Reports & Quarterly Earnings Call Transcripts).

It upgrades standard RAG with **layout-aware table parsing (Docling)**, **metadata-filtered hybrid search (Qdrant + BM25)**, **cross-encoder reranking (`bge-reranker-v2-m3`)**, **Corrective RAG (CRAG) self-correction**, a **Python sandbox calculator** for zero math hallucination, and **dual quantitative evaluation (IR metrics + RAGAS)**.

---

## System Architecture

```text
Financial PDFs (Annual Reports + Earnings Transcripts)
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
  Query Router & Decomposer (Metadata Filters + Sub-Queries)
         │
         ▼
  Hybrid Retrieval (Top-25) ──► Cross-Encoder Reranker (Top-5)
         │
         ▼
  CRAG Relevance Grader
    ├── Relevant ──► Grounded Generation + Python Calculator
    └── Low Score ─► Query Rewrite & Re-retrieve (or Refuse)
         │
         ▼
  Strict Inline Citations ([TCS_Q3_FY26.pdf | Pg 14])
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
| **LLM (CRAG & Gen)** | `openai/gpt-oss-120b` (Groq API) / `Gemini` |
| **Evaluation** | IR Ablation (`Recall@k`, `MRR`, `NDCG@10`) + `RAGAS` |

---

## Project Structure

```text
FinRAG/
├── data/
│   ├── raw/            # Raw NSE/BSE Annual Reports & Transcripts (gitignored)
│   └── processed/      # Parsed Markdown, BM25 vocab & parent store
├── ingestion/          # Docling PDF/table parsing, manifest & hierarchical chunking
├── retrieval/          # Qdrant indexing, hybrid search & BGE cross-encoder reranking
├── crag/               # Query decomposition, relevance grading, rewrite & generation
├── tools/              # Safe AST Python calculator for financial ratios & YoY math
├── evals/              # 40-Q golden dataset, IR ablation & RAGAS benchmarks
├── notebooks/          # Kaggle T4 x2 / Colab GPU ingestion & eval notebooks
├── main.py             # CLI entrypoint (ingest, ingest-manifest, query, eval)
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Retrieval Evaluation (32 Answerable Queries across 3 Tiers)

| System | Recall@5 | Recall@10 | MRR | NDCG@10 | P@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense (`bge-m3`) | 0.6562 | 0.7656 | 0.5540 | 0.5903 | 0.1438 |
| Sparse (`BM25`) | 0.7812 | 0.8438 | **0.7969** | **0.7625** | 0.1875 |
| Hybrid (`RRF`) | 0.7969 | 0.8281 | 0.7138 | 0.7158 | 0.1875 |
| **Hybrid + Reranker (`bge-reranker-v2-m3`)** | **0.8125** | **0.8594** | 0.6990 | 0.7067 | **0.1938** |

**Tier-wise `Recall@5`:**

| System | Direct (12) | Indirect (10) | Multi-Hop (10) |
| :--- | :---: | :---: | :---: |
| Dense (`bge-m3`) | 0.8333 | 0.9000 | 0.2000 |
| Sparse (`BM25`) | 0.9167 | 0.9000 | **0.5000** |
| Hybrid (`RRF`) | 0.9167 | **1.0000** | 0.4500 |
| **Hybrid + Reranker** | **1.0000** | 0.9000 | **0.5000** |

> *CRAG Guardrails (`citation_coverage`, `refusal_accuracy`) & RAGAS generation benchmark queued for next run.*
