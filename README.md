# FinRAG 📊
**Corrective & Hybrid Multimodal Financial RAG System**

FinRAG is a modular, production-grade Retrieval-Augmented Generation (RAG) pipeline built over messy, real-world corporate financial filings (**NSE Quarterly Results, Investor Presentations & Earnings Call Transcripts**).

It upgrades naive RAG with **layout-aware table parsing (`Docling`)**, **Vision LLM chart-to-table extraction (`qwen/qwen3.8-27b` / `gemini-2.5-flash`)**, **cross-page transcript continuity & hierarchical parent-child chunking**, **4 switchable BGE + BM25 hybrid Qdrant indexes**, **Cohere `rerank-v3.5` + `bge-reranker-v2-m3` reranking**, **parallel multi-hop Corrective RAG (CRAG)**, an **AST-safe Python financial calculator**, and **stage-level latency/token telemetry with disk TTL caching**.

---

## System Architecture

```text
Financial PDFs (10 NSE Filings · 351 Pages: Results + Presentations + Transcripts)
         │
         ├──► Layout-Aware Parsing (Docling → Markdown Tables + Text)
         └──► Vision Chart Extractor (pypdfium2 → Groq/Gemini Vision → Markdown Tables)
         │
         ▼
  Cross-Page Transcript Merger & Hierarchical Parent-Child Chunker
  (Contiguous Q&A streams · Row-safe table splitting · 283 Parents / 516 Children)
         │
         ▼
  Multi-Index Qdrant Stores (bge-small / bge-base / bge-large / bge-m3 + BM25 Sparse)
         │
         ▼
  FinCRAGPipeline
    ├──► Config-Scoped Disk TTL Cache (data/cache/query_cache.json)
    ├──► Query Router & Decomposer (GPT OSS 20B · Metadata Filters + Sub-Queries)
    │
    ▼  (Parallel Multi-Hop Execution via ThreadPoolExecutor)
  Metadata-Filtered Hybrid RRF (Top-20) ──► SmartReranker (Cohere v3.5 → BGE v2-m3)
    │
    ▼
  CRAG Relevance Grader (GPT OSS 20B)
    ├── Relevant ──► Grounded Synthesis (GPT OSS 120B) + AST Python Calculator
    └── Low Score ─► Query Rewrite & Re-retrieve (or Strict Refusal)
         │
         ▼
  Inline Page Citations ([HDFCBANK_Q3FY26_Presentation.pdf | Pg 30]) + Live Telemetry
```

---

## Core Engineering Features

- **Multimodal Chart Slide Enrichment ([`ingestion/chart_extractor.py`](ingestion/chart_extractor.py))**: Presentation decks store critical KPIs (NIM, book value/share, deposit/advance growth, capital ratios) inside embedded charts (`<!-- image -->`). FinRAG identifies chart-candidate slides, renders pages offline via `pypdfium2`, extracts structured Markdown tables via Vision LLMs with automatic `429` OTPM backoff + daily TPD checkpointing, and turns previously empty slides into searchable table chunks (`56/56` banking presentation chart slides enriched).
- **Structure- & Continuity-Aware Chunking ([`ingestion/chunker.py`](ingestion/chunker.py))**: Preserves Markdown tables cleanly (repeating table headers if an oversized table must split at row boundaries), compacts Docling whitespace padding to protect LLM context budgets, merges consecutive `earnings_transcript` pages per document using synthetic `<!-- page:N -->` markers so management Q&A never breaks across page boundaries, and prepends Anthropic-style contextual metadata prefixes to every child chunk.
- **4 Switchable BGE Indexes + Hybrid RRF ([`retrieval/pipeline.py`](retrieval/pipeline.py))**: Supports instant index switching across `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5` (default), `BAAI/bge-large-en-v1.5`, and `BAAI/bge-m3`, fused with `rank-bm25`-style sparse scoring via Reciprocal Rank Fusion (RRF), parent-document deduplication, and SQLite thread safety locking.
- **Dual-Backend Smart Reranking ([`retrieval/reranker.py`](retrieval/reranker.py))**: Uses Cohere `rerank-v3.5` (`httpx` REST client) as a fast cloud primary reranker with automatic fallback to local `BAAI/bge-reranker-v2-m3`, keeping CPU response latency fast while preserving cross-encoder precision.
- **Parallel Multi-Hop CRAG + Guardrails ([`crag/pipeline.py`](crag/pipeline.py))**: Routes queries with metadata filters (`company`, `fiscal_year`, `quarter`, `doc_type`), executes multi-hop sub-queries concurrently using `ThreadPoolExecutor` + `contextvars`, verifies relevance via a `20B` grader with automatic filter relaxation and query rewriting, enforces zero-hallucination refusal on out-of-scope questions, and runs arithmetic in a safe AST calculator ([`tools/calculator.py`](tools/calculator.py)).
- **Production Observability & Speed ([`crag/telemetry.py`](crag/telemetry.py), [`crag/cache.py`](crag/cache.py))**: Tracks per-stage latency (`routing`, `retrieval`, `grading`, `generation`, `total_ms`) and per-model token usage, backed by a config-scoped disk TTL cache (keyed by normalized query, active index path, embedding model, reranker mode, and retrieval params).

---

## Corpus Coverage (10 Official NSE Filings · 351 Pages)

Defined in [`ingestion/manifest.json`](ingestion/manifest.json):

| Company | Period | Document Type | Source File |
| :--- | :--- | :--- | :--- |
| `HDFCBANK` | Q3 FY26 | Earnings Transcript | `HDFCBANK_Q3FY26_Transcript.pdf` |
| `HDFCBANK` | Q3 FY26 | Investor Presentation | `HDFCBANK_Q3FY26_Presentation.pdf` |
| `HDFCBANK` | Q3 FY26 | Financial Results | `HDFCBANK_Q3FY26_Financial_Results.pdf` |
| `HDFCBANK` | Q3 FY25 | Investor Presentation | `HDFCBANK_Q3FY25_Presentation.pdf` |
| `ICICIBANK` | Q3 FY26 | Earnings Transcript | `ICICIBANK_Q3FY26_Transcript.pdf` |
| `ICICIBANK` | Q3 FY26 | Investor Presentation | `ICICIBANK_Q3FY26_Presentation.pdf` |
| `ICICIBANK` | Q3 FY26 | Financial Results | `ICICIBANK_Q3FY26_Financial_Results.pdf` |
| `ICICIBANK` | Q4 FY26 | Earnings Transcript | `ICICIBANK_Q4FY26_Transcript.pdf` |
| `RELIANCE` | Q3 FY26 | Media Release / Results | `RELIANCE_Q3FY26_Media_Release.pdf` |
| `RELIANCE` | Q3 FY26 | Investor Presentation | `RELIANCE_Q3FY26_Presentation.pdf` |

**Current Index Stats (after Vision chart enrichment + cross-page transcript chunking):** `283` parent chunks · `516` child chunks per BGE Qdrant index (`170` table parent chunks).

---

## Tech Stack

| Layer | Implementation |
| :--- | :--- |
| **Parsing & Vision** | `Docling` (tables/text) + `pypdfium2` + `qwen/qwen3.8-27b` (Groq Vision) / `gemini-2.5-flash` |
| **Embeddings** | `BAAI/bge-base-en-v1.5` (default), `bge-small-en-v1.5`, `bge-large-en-v1.5`, `bge-m3` |
| **Vector DB & Sparse** | Local `Qdrant` Hybrid (Dense + BM25 Sparse + Payload Filtering) |
| **Reranker** | `SmartReranker` — `Cohere rerank-v3.5` primary + `BAAI/bge-reranker-v2-m3` fallback |
| **LLMs (Split Tier)** | `openai/gpt-oss-20b` (Routing, CRAG Grading, Rewrite) + `openai/gpt-oss-120b` (Synthesis) via Groq / Gemini |
| **Backend & UI** | `FastAPI` (`/health`, `/query`, `/cache/clear`) · `Streamlit` Split-Screen App |
| **Cloud Indexing** | Kaggle `GPU T4 x2` multi-embedding notebook (`notebooks/kaggle_t4x2_pipeline.ipynb`) |

---

## Evaluation & Verified Smoke Results

### 1. Pre-Upgrade Retrieval Ablation (32 Answerable Queries · Baseline 485 Chunks)
From [`evals/retrieval_ablation_results.json`](evals/retrieval_ablation_results.json) & [`evals/ablation_minilm.json`](evals/ablation_minilm.json) (prior to Vision chart extraction & parallel multi-hop upgrades):

| Retrieval Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | CPU Time (32 Q) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense (`bge-m3`)** | 0.6719 | 0.7344 | 0.6594 | 0.6462 | 8.86s |
| **Sparse (`BM25`)** | **0.7188** | **0.7969** | 0.6777 | 0.6879 | 9.72s |
| **Hybrid (`RRF` + Parent Dedup)** | **0.7188** | 0.7188 | **0.7344** | **0.6981** | 10.44s |
| **Hybrid + `ms-marco-MiniLM-L-6-v2`** | 0.6719 | 0.7969 | 0.5805 | 0.6052 | 74.82s |
| **Hybrid + `bge-reranker-v2-m3`** *(Kaggle T4 GPU)* | **0.8125** | **0.8594** | 0.6990 | 0.7067 | GPU accelerated |

- **Hybrid RRF Tier Breakdown (`Recall@5`)**: `Direct` **0.9167** (11/12) · `Indirect` **0.9000** (9/10) · `Multi-Hop` **0.3000** (3/10) — directly motivating parallel multi-hop retrieval (`top_n=4`, `top_k=20`), Cohere reranking, and chart extraction.

### 2. CRAG Guardrail Benchmark (40 Queries · `20B` + `120B` · Hybrid RRF Baseline)
From [`evals/crag_results.json`](evals/crag_results.json):
- **Refusal Accuracy on Unanswerable Queries**: **`100.0%` (`8 / 8`)** — zero hallucinations on out-of-scope questions.
- **Citation Coverage (When Answered)**: **`94.7%` (`18 / 19`)** (`56.25%` across all 32 answerable queries before chart/multi-hop upgrades).
- **Avg Query Retries**: **`0.25`** (`370.46s` total across 40 queries).

### 3. Post-Upgrade Live Verification (`516` Chunks / `283` Parents · Cohere + Parallel CRAG)
Verified end-to-end on freshly built Kaggle indexes (no cache):
- **Chart-Slide Comparison** (*HDFC Bank NIM & standalone book value/share Q3 FY26 vs Q3 FY25*): Answered in **`6.85s`** (`4` sub-queries, `0` retries, `11,114` tokens) — accurately pulled **NIM `3.35%` vs `3.43%`** and **Book Value `₹ 353` vs `₹ 632`** directly from Vision-enriched chart slides (`Pg 3`, `Pg 13`, `Pg 14`, `Pg 30`).
- **Cross-Bank Multi-Hop Comparison** (*HDFC vs ICICI CET-1 ratio & deposit growth in Q3 FY26*): Answered with **`4` sub-queries, `0` retries, `0` refusals** (`14,317` tokens) — cited HDFC CET-1 **`17.4%`** (`Pg 3`), deposit growth **`12.2% YoY / 1.5% QoQ`** (`Pg 7` Vision chart), ICICI CET-1 **`16.46%`** (`Transcript Pg 5`), and deposit growth **`8.7% YoY`** (`Presentation Pg 14`).

---

## Project Structure

```text
FinRAG/
├── api/
│   └── server.py                    # FastAPI REST backend (/health, /query, /cache/clear)
├── crag/
│   ├── cache.py                     # Config-scoped disk TTL query cache
│   ├── generator.py                 # Grounded answer synthesis + AST calculator tool calls
│   ├── grader.py                    # Relevance grading & CRAG query rewriting
│   ├── llm.py                       # Unified Groq / Gemini client with token telemetry
│   ├── pipeline.py                  # Parallel multi-hop FinCRAGPipeline orchestrator
│   ├── router.py                    # Metadata filter extraction & sub-query decomposer
│   └── telemetry.py                 # Thread-safe stage latency & token usage tracker
├── data/
│   ├── raw/                         # Raw NSE PDFs (gitignored)
│   ├── processed/                   # parsed_pages.json (tracked) + parent_store.json + bm25_sparse.json
│   └── cache/                       # Disk TTL query cache (gitignored)
├── evals/
│   ├── build_golden_dataset.py      # Tiered golden benchmark generator
│   ├── golden_dataset.json          # 40-question tiered evaluation set
│   ├── ir_metrics.py                # Recall@k, Precision@k, MRR, NDCG@10 ablation runner
│   └── ragas_eval.py                # End-to-end CRAG guardrails & LLM-as-Judge evaluator
├── ingestion/
│   ├── chart_extractor.py           # pypdfium2 + Groq/Gemini Vision chart-to-table enricher
│   ├── chunker.py                   # Cross-page transcript + table-aware parent-child chunker
│   ├── manifest.json                # Official NSE filing metadata manifest
│   ├── metadata.py                  # Pydantic schemas (DocumentMetadata, ParentChunk, ChildChunk)
│   └── parser.py                    # Docling page-wise PDF to Markdown parser
├── notebooks/
│   └── kaggle_t4x2_pipeline.ipynb   # One-click Kaggle GPU T4 x2 builder for all 4 BGE indexes
├── retrieval/
│   ├── embedder.py                  # BGE dense embedder + financial tokenizer + BM25 vectorizer
│   ├── pipeline.py                  # Hybrid RRF search + parent deduplication + SmartReranker
│   ├── reranker.py                  # Cohere rerank-v3.5 primary + BGE-v2-m3 fallback
│   └── vector_store.py              # Local Qdrant hybrid vector store & parent store I/O
├── tools/
│   └── calculator.py                # Safe AST math evaluator (ratios, YoY/QoQ %, differences)
├── app.py                           # Split-screen Streamlit UI with index switcher & CRAG trace
├── main.py                          # CLI entrypoint (ingest, enrich-charts, query, eval)
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup
```powershell
pip install -r requirements.txt
copy .env.example .env
```
Populate `.env` with `GROQ_API_KEY` (required) and optionally `COHERE_API_KEY` (fast cloud reranking) / `GEMINI_API_KEY` (vision or LLM fallback).

### 2. Run Interactive UI or REST API
```powershell
# Split-Screen Streamlit UI (recommended)
streamlit run app.py

# FastAPI Backend (POST /query · GET /health · POST /cache/clear)
uvicorn api.server:app --reload
```

### 3. CLI Workflows
```powershell
# Single query with telemetry summary (pass --no-cache to bypass disk cache)
python main.py query "Compare HDFC Bank and ICICI Bank Q3 FY26 CET-1 capital ratio and deposit growth"

# Vision chart enrichment on remaining chart slides (auto-resumes via chart_extracted flag)
python main.py enrich-charts --max-pages 20 --provider groq

# Ingestion & Evaluation
python main.py ingest-manifest --recreate
python main.py eval --dataset evals/golden_dataset.json --include-crag
```

### 4. Re-Indexing on Kaggle (`GPU T4 x2`)
Run [`notebooks/kaggle_t4x2_pipeline.ipynb`](notebooks/kaggle_t4x2_pipeline.ipynb) on Kaggle (`Accelerator: GPU T4 x2`, `Internet: ON`) to rebuild all 4 BGE indexes + `parent_store.json` + `bm25_sparse.json` into `finrag_all_indexes.zip`, then extract into the project root:
```powershell
if (Test-Path qdrant_indexes) { Remove-Item -Recurse -Force qdrant_indexes }
if (Test-Path data\cache\query_cache.json) { Remove-Item -Force data\cache\query_cache.json }
Expand-Archive -Path "$env:USERPROFILE\Downloads\finrag_all_indexes.zip" -DestinationPath "." -Force
```
