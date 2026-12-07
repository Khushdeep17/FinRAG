# FinRAG 📊
**Corrective & Hybrid Multimodal Financial RAG System**

FinRAG is a modular, production-grade Retrieval-Augmented Generation (RAG) pipeline built over messy, real-world corporate financial filings (**NSE Quarterly Results, Investor Presentations & Earnings Call Transcripts**).

It upgrades naive RAG with **layout-aware table parsing (`Docling`)**, **Vision LLM chart-to-table extraction (`qwen/qwen3.8-27b` / `gemini-2.5-flash`)**, **cross-page transcript continuity & hierarchical parent-child chunking**, **hybrid `BAAI/bge-base-en-v1.5` + BM25 Qdrant retrieval**, **Cohere `rerank-v3.5` + `bge-reranker-v2-m3` reranking**, **LangGraph parallel multi-hop Corrective RAG (CRAG)**, an **AST-safe Python financial calculator**, and **stage-level latency/token telemetry with disk TTL caching**.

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
  (Contiguous Q&A streams · Row-safe table splitting · 281 Parents / 634 Children)
         │
         ▼
  Hybrid Qdrant Store (BAAI/bge-base-en-v1.5 768d + BM25 Sparse)
         │
         ▼
  FinCRAGPipeline
    ├──► Config-Scoped Disk TTL Cache (data/cache/query_cache.json)
    ├──► Query Router & Decomposer (GPT OSS 20B · Metadata Filters + Sub-Queries)
    │
    ▼  (Parallel Multi-Hop Execution via LangGraph Send)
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
- **Hybrid Dense + BM25 RRF ([`retrieval/pipeline.py`](retrieval/pipeline.py))**: Combines `BAAI/bge-base-en-v1.5` (`768-dim`) dense vectors with single-IDF BM25 sparse scoring via Reciprocal Rank Fusion (RRF), parent-document deduplication, startup `index_manifest.json` fingerprint verification, and SQLite thread safety locking.
- **Dual-Backend Smart Reranking ([`retrieval/reranker.py`](retrieval/reranker.py))**: Uses Cohere `rerank-v3.5` (`httpx` REST client) as a fast cloud primary reranker with automatic fallback to local `BAAI/bge-reranker-v2-m3`, keeping CPU response latency fast while preserving cross-encoder precision.
- **Parallel Multi-Hop CRAG + Guardrails ([`crag/pipeline.py`](crag/pipeline.py))**: Routes queries with metadata filters (`company`, `fiscal_year`, `quarter`, `doc_type`), executes multi-hop sub-queries concurrently using a LangGraph `StateGraph` (`Send` fan-out + cyclic retrieve/grade/rewrite subgraph), verifies relevance via a `20B` grader with automatic filter relaxation and query rewriting, enforces zero-hallucination refusal on out-of-scope questions, and runs arithmetic in a safe AST calculator ([`tools/calculator.py`](tools/calculator.py)).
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

**Current Index Stats:** `281` parent chunks · `634` child chunks in `qdrant_indexes/bge_base_en_v1_5`.

---

## Tech Stack

| Layer | Implementation |
| :--- | :--- |
| **Parsing & Vision** | `Docling` (tables/text) + `pypdfium2` + `qwen/qwen3.8-27b` (Groq Vision) / `gemini-2.5-flash` |
| **Embeddings** | `BAAI/bge-base-en-v1.5` (768-dim) |
| **Vector DB & Sparse** | Local `Qdrant` Hybrid (Dense + BM25 Sparse + Payload Filtering) |
| **Reranker** | `SmartReranker` — `Cohere rerank-v3.5` primary + `BAAI/bge-reranker-v2-m3` fallback |
| **Orchestration** | `LangGraph` `StateGraph` (Parallel `Send` Fan-Out + Cyclic CRAG Retry Subgraph) |
| **LLMs (Split Tier)** | `openai/gpt-oss-20b` (Routing, CRAG Grading, Rewrite) + `openai/gpt-oss-120b` (Synthesis) via Groq / Gemini |
| **Backend & UI** | `FastAPI` (`/health`, `/query`, `/cache/clear`) · `Streamlit` Split-Screen App |
| **Cloud Indexing** | Kaggle `GPU T4 x2` index builder (`notebooks/kaggle_t4x2_pipeline.ipynb`) |

---

## Evaluation & Verified Results

Full 4-stage evaluation artifacts are consolidated in [`evals/generation_eval_report.json`](evals/generation_eval_report.json) (`40` golden queries = `32` answerable + `8` unanswerable, `no-cache`, Cohere `rerank-v3.5`, Groq split-tier `openai/gpt-oss-120b` + `20b`, commit `f5e71ca`).

### 1. Retrieval Ablation (`32` Answerable Queries · `634` Children / `281` Parents · `BAAI/bge-base-en-v1.5`)
Measured via [`evals/ir_metrics.py`](evals/ir_metrics.py) on [`evals/golden_dataset.json`](evals/golden_dataset.json) (`top_k=25`, `top_n=10`):

| Retrieval Mode | Recall@5 | Recall@10 | Precision@5 | MRR | NDCG@10 | Time (32 Q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense (`bge-base-en-v1.5`)** | 0.7344 | 0.7500 | 0.1813 | 0.5453 | 0.5740 | 10.03s |
| **Sparse (`BM25`)** | 0.7969 | 0.8594 | 0.2125 | 0.6846 | 0.7146 | 9.45s |
| **Hybrid (`RRF` + Parent Dedup)** | 0.7812 | **0.8906** | 0.2063 | 0.6537 | 0.6938 | 10.37s |
| **Hybrid + Cohere (`rerank-v3.5`)** | **0.8125** | 0.8594 | **0.2188** | **0.7823** | **0.7690** | 213.66s* |

<sub>*Includes `6.5s` trial-key inter-call pacing (`--cohere-delay 6.5`).</sub>

- **Hybrid + Cohere Tier Breakdown:** `Direct` (`R@5 1.0000 · R@10 1.0000 · MRR 0.9028 · NDCG@10 0.9276`) · `Indirect` (`R@5 0.9000 · R@10 1.0000 · MRR 0.8667 · NDCG@10 0.8987`) · `Multi-Hop` (`R@5 0.5000 · R@10 0.5500 · MRR 0.5533 · NDCG@10 0.4490` pre-decomposition; end-to-end CRAG splits multi-hop queries into parallel `Send()` sub-queries).

### 2. End-to-End CRAG, Auto-Metrics, Cross-Family Judge & Manual Grading (`40` Queries)
Evaluated across [`evals/generation_eval.py`](evals/generation_eval.py), [`evals/auto_metrics.py`](evals/auto_metrics.py), cross-family Groq LLM-as-Judge (`qwen/qwen3.8-27b`), and 40/40 human `0/1/2` spot-check grading ([`evals/manual_grades.json`](evals/manual_grades.json)):

| Tier | N | Refusal Rate | Cite Hit | Cite Consistency | Judge (F / C / A) | Manual Score (`[0/1/2]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Direct** | 12 | 8.33% | 83.33% | 91.67% | 5.00 / 4.33 / 4.33 | **83.33%** (`[2, 0, 10]`) |
| **Indirect** | 10 | 20.00% | 60.00% | 60.00% | 3.90 / 2.90 / 2.80 | **55.00%** (`[3, 3, 4]`) |
| **Multi-Hop** | 10 | 30.00% | 50.00% | 60.00% | 4.50 / 3.20 / 2.40 | **40.00%** (`[4, 4, 2]`) |
| **Unanswerable** | 8 | **100.00%** | — | — | — | **100.00%** (`[0, 0, 8]`) |
| **Overall** | **40** | **100.00%*** | **65.62%** | **71.88%** | **4.50 / 3.53 / 3.25** *(N=32)* | **68.75%** (`[9, 7, 24]`) |

<sub>*`100.00%` unanswerable refusal accuracy (`8/8`); false refusal rate on answerable tiers is `18.75%`.</sub>

- **Deterministic Reliability & Latency ([`evals/auto_metrics.py`](evals/auto_metrics.py)):** Citation presence **`75.00%`**, calculator invocation **`21.88%`** (`1` error on `q_28`: 2-arg `abs(19.9, 15.4)`), **`0`** grader/router/rewriter failures, `avg_retries = 0.15` (`0.75` on unanswerable, `0.00` on answerable), `p50 = 13,337ms` / `p95 = 44,422ms` (`avg = 18,105ms`), `187,294` total tokens (`4,682.4` avg/query).
- **Judge & Human Alignment:** Cross-family `qwen/qwen3.8-27b` flagged `4/32` (`12.5%`) hallucinations and achieved **`r = 0.93` Pearson correlation** with human `0/1/2` manual grades (`60.0%` full-correct rate, `1.375 / 2.0` avg score).
- **Baseline Diagnostic Findings:** Out-of-scope safety (`100%`) and single-fact direct lookups (`83.33%` human, `5.00` judge faithfulness) are strong; primary error clusters on `eval-v1` are subsidiary vs. parent routing (`q_08`, `q_17`, `q_24`), transcript synthesis hallucinations (`q_14`, `q_16`, `q_19`), `30%` multi-hop false refusals, and multi-hop evidence coverage.

### 3. Single-Query Live Trace Highlight
Verified via `python main.py query "Compare HDFC Bank and ICICI Bank Q3 FY26 CET-1 capital ratio" --no-cache`:
- **Execution:** **`5,369ms`** (`2` parallel `Send` sub-queries, `0` retries, `11,419` tokens; stages: `routing=1036ms | retrieval=774ms | reranking=1224ms | grading=1440ms | math_extraction=1062ms | generation=1529ms`) citing HDFC **17.4%** vs. ICICI **16.46%** standalone / **16.27%** consolidated.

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
│   ├── pipeline.py                  # LangGraph CRAG StateGraph orchestrator (FinCRAGPipeline)
│   ├── router.py                    # Metadata filter extraction & sub-query decomposer
│   └── telemetry.py                 # Thread-safe stage latency & token usage tracker
├── data/
│   ├── raw/                         # Raw NSE PDFs (gitignored)
│   ├── processed/                   # parsed_pages.json (tracked) + parent_store.json + bm25_sparse.json
│   └── cache/                       # Disk TTL query cache (gitignored)
├── evals/
│   ├── auto_metrics.py              # Deterministic citation hit, consistency, refusal, and latency stats
│   ├── build_golden_dataset.py      # Tiered golden benchmark generator
│   ├── generation_eval.py           # Resumable CRAG capture & cross-family Groq LLM-as-Judge (qwen/qwen3.8-27b)
│   ├── generation_eval_report.json  # Consolidated 4-stage evaluation report
│   ├── golden_dataset.json          # 40-question tiered evaluation set (32 answerable + 8 unanswerable)
│   ├── ir_metrics.py                # Recall@k, Precision@k, MRR, NDCG@10 ablation runner
│   ├── manual_grades.json           # 40-query human manual grades (0/1/2)
│   └── manual_grades.py             # Interactive human 0/1/2 grading CLI & unified eval report builder
├── ingestion/
│   ├── chart_extractor.py           # pypdfium2 + Groq/Gemini Vision chart-to-table enricher
│   ├── chunker.py                   # Cross-page transcript + table-aware parent-child chunker
│   ├── manifest.json                # Official NSE filing metadata manifest
│   ├── metadata.py                  # Pydantic schemas (DocumentMetadata, ParentChunk, ChildChunk)
│   └── parser.py                    # Docling page-wise PDF to Markdown parser
├── notebooks/
│   └── kaggle_t4x2_pipeline.ipynb   # One-click Kaggle GPU T4 x2 builder for BAAI/bge-base-en-v1.5 + BM25 index
├── retrieval/
│   ├── embedder.py                  # BAAI/bge-base-en-v1.5 dense embedder + financial tokenizer + BM25 vectorizer
│   ├── pipeline.py                  # Hybrid RRF search + parent deduplication + SmartReranker
│   ├── reranker.py                  # Cohere rerank-v3.5 primary + BGE-v2-m3 fallback
│   └── vector_store.py              # Local Qdrant hybrid vector store & parent store I/O
├── tests/                           # 6 pytest test suites (chunking, indexing, CRAG, UI/API, evals)
├── tools/
│   └── calculator.py                # Safe AST math evaluator (ratios, YoY/QoQ %, differences)
├── app.py                           # Split-screen Streamlit UI with CRAG trace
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

# Ingestion & Modular Resumable Evaluation
python main.py ingest-manifest --recreate
python main.py eval --stage retrieval --reranker cohere --cohere-delay 6.5
python main.py eval --stage capture --reranker cohere --cohere-delay 6.5 --delay 4.0
python main.py eval --stage score --delay 3.0   # runs auto + judge on saved capture
python main.py eval --stage manual              # interactive 0/1/2 grading + unified report

# Unit Tests
pytest -v
```

### 4. Re-Indexing on Kaggle (`GPU T4 x2`)
Run [`notebooks/kaggle_t4x2_pipeline.ipynb`](notebooks/kaggle_t4x2_pipeline.ipynb) on Kaggle (`Accelerator: GPU T4 x2`, `Internet: ON`) to rebuild the `BAAI/bge-base-en-v1.5` Qdrant index + `parent_store.json` + `bm25_sparse.json` + `index_manifest.json` into `finrag_indexes.zip`, then extract into the project root:
```powershell
if (Test-Path qdrant_indexes) { Remove-Item -Recurse -Force qdrant_indexes }
if (Test-Path data\cache\query_cache.json) { Remove-Item -Force data\cache\query_cache.json }
Expand-Archive -Path "$env:USERPROFILE\Downloads\finrag_indexes.zip" -DestinationPath "." -Force
```
