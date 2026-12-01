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
| **Parsing** | `Docling` (layout-aware PDF & table extraction) |
| **Embeddings** | `BAAI/bge-m3` |
| **Vector DB** | `Qdrant` (Hybrid Dense + Sparse + Metadata Filtering) |
| **Reranker** | `BAAI/bge-reranker-v2-m3` (Cross-Encoder) |
| **LLM (CRAG & Gen)** | `Llama-3.3-70B` (Groq) / `Gemini` |
| **Evaluation** | `RAGAS` + IR Metrics (`Recall@k`, `MRR`, `NDCG@10`) |

---

## Project Structure

```text
FinRAG/
├── data/
│   ├── raw/            # Raw NSE/BSE Annual Reports & Transcripts (gitignored)
│   └── processed/      # Parsed Markdown & parent-child chunks (gitignored)
├── ingestion/          # Docling PDF/table parsing & hierarchical chunking
├── retrieval/          # Qdrant indexing, hybrid search & BGE cross-encoder reranking
├── crag/               # Query decomposition, relevance grading, rewrite & generation
├── tools/              # Safe Python calculator for financial ratios & YoY math
├── evals/              # Golden dataset (40-50 Q&A), IR metrics & RAGAS benchmarks
├── notebooks/          # Google Colab T4 GPU scripts for heavy embedding/parsing
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Evaluation (Planned Benchmarks)

- **Retrieval**: `Recall@5`, `Recall@10`, `MRR`, `NDCG@10` across Direct, Indirect, and Multi-Hop Comparison queries.
- **Generation (RAGAS)**: `Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`.
