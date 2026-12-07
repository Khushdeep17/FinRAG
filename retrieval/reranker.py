import os
import threading
import time
from typing import Dict, List, Optional

import httpx
import torch
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

load_dotenv()


def _expand_to_parents(
    scored: List[dict],
    parent_store: Dict[str, dict] | None,
    top_n: int,
    backend_label: str,
) -> List[dict]:
    """Resolve reranked child chunks to deduplicated parent contexts."""
    if parent_store is None:
        out = []
        for item in scored[:top_n]:
            copy = dict(item)
            copy["reranker_used"] = backend_label
            out.append(copy)
        return out

    seen_parents = set()
    expanded: List[dict] = []
    for item in scored:
        pid = item.get("parent_id")
        if pid and pid in parent_store and pid not in seen_parents:
            seen_parents.add(pid)
            parent_record = parent_store[pid]
            expanded.append(
                {
                    "parent_id": pid,
                    "chunk_id": item.get("chunk_id"),
                    "text": parent_record["text"],
                    "child_text": item["text"],
                    "rerank_score": item["rerank_score"],
                    "rrf_score": item.get("rrf_score", 0.0),
                    "reranker_used": backend_label,
                    "metadata": parent_record["metadata"],
                }
            )
        elif not pid or pid not in parent_store:
            copy = dict(item)
            copy["reranker_used"] = backend_label
            expanded.append(copy)

        if len(expanded) >= top_n:
            break

    return expanded


class CohereReranker:
    """
    Zero-CPU-load cloud reranker using Cohere Rerank API v2 (default: rerank-v3.5).
    """

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        timeout: float = 15.0,
        min_interval_sec: float | None = None,
        max_retries: int = 4,
        retry_backoff: float = 3.0,
    ):
        self.api_key = api_key or os.getenv("COHERE_API_KEY", "")
        if not self.api_key:
            raise ValueError("COHERE_API_KEY is not set.")
        self.model_name = model_name or os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")
        self.timeout = timeout
        if min_interval_sec is None:
            min_interval_sec = float(os.getenv("COHERE_MIN_INTERVAL_SEC", "0.0") or 0.0)
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._rate_lock = threading.Lock()
        self._next_allowed_ts = 0.0

    def _pace(self) -> None:
        if self.min_interval_sec <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait_sec = max(0.0, self._next_allowed_ts - now)
            self._next_allowed_ts = max(now, self._next_allowed_ts) + self.min_interval_sec
        if wait_sec > 0:
            time.sleep(wait_sec)

    @staticmethod
    def _retry_delay(resp: httpx.Response | None, fallback_delay: float) -> float:
        if resp is not None:
            raw = resp.headers.get("Retry-After")
            if raw:
                try:
                    return max(fallback_delay, float(raw))
                except ValueError:
                    pass
        return fallback_delay

    @property
    def backend_label(self) -> str:
        return f"cohere:{self.model_name}"

    def rerank(
        self,
        query: str,
        candidates: List[dict],
        parent_store: Dict[str, dict] | None = None,
        top_n: int = 5,
    ) -> List[dict]:
        if not candidates:
            return []

        docs = [c["text"] for c in candidates]
        results = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                resp = httpx.post(
                    "https://api.cohere.com/v2/rerank",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model_name,
                        "query": query,
                        "documents": docs,
                        "top_n": len(docs),
                    },
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                results = resp.json().get("results", [])
                break
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                retryable = status == 429 or status >= 500
                if attempt >= self.max_retries or not retryable:
                    raise
                delay = self._retry_delay(exc.response, self.retry_backoff * (2 ** attempt))
                with self._rate_lock:
                    self._next_allowed_ts = max(
                        self._next_allowed_ts, time.monotonic() + delay
                    )
                time.sleep(delay)
            except httpx.TransportError:
                if attempt >= self.max_retries:
                    raise
                delay = self.retry_backoff * (2 ** attempt)
                time.sleep(delay)

        results = results or []

        scored: List[dict] = []
        for r in results:
            idx = r["index"]
            item = dict(candidates[idx])
            item["rerank_score"] = float(r["relevance_score"])
            scored.append(item)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return _expand_to_parents(scored, parent_store, top_n, f"cohere:{self.model_name}")


class CrossEncoderReranker:
    """
    Local Cross-Encoder reranker (default: BAAI/bge-reranker-v2-m3).
    """

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(self.model_name, device=device)
        self._lock = threading.Lock()

    @property
    def backend_label(self) -> str:
        return f"local:{self.model_name}"

    def rerank(
        self,
        query: str,
        candidates: List[dict],
        parent_store: Dict[str, dict] | None = None,
        top_n: int = 5,
    ) -> List[dict]:
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        with self._lock:
            scores = self.model.predict(pairs, show_progress_bar=False)

        scored = []
        for candidate, score in zip(candidates, scores):
            item = dict(candidate)
            item["rerank_score"] = float(score)
            scored.append(item)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return _expand_to_parents(scored, parent_store, top_n, f"local:{self.model_name}")


class SmartReranker:
    """
    Primary: Cohere Rerank API (rerank-v3.5) for ~0.3s latency and 0% CPU load.
    Fallback: Local CrossEncoderReranker (BAAI/bge-reranker-v2-m3) if COHERE_API_KEY
    is missing or the API call fails.
    """

    def __init__(
        self,
        cohere_model: str | None = None,
        local_model: str | None = None,
        prefer_cohere: bool = True,
        allow_fallback: bool = True,
        cohere_min_interval_sec: float | None = None,
    ):
        self.cohere_model = cohere_model
        self.local_model = local_model
        self.prefer_cohere = prefer_cohere
        self.allow_fallback = allow_fallback
        self.cohere_min_interval_sec = cohere_min_interval_sec
        self._cohere: Optional[CohereReranker] = None
        self._local: Optional[CrossEncoderReranker] = None
        self._local_lock = threading.Lock()

        if prefer_cohere and os.getenv("COHERE_API_KEY"):
            try:
                cohere_kwargs = {"model_name": cohere_model}
                if cohere_min_interval_sec is not None:
                    cohere_kwargs["min_interval_sec"] = cohere_min_interval_sec
                self._cohere = CohereReranker(**cohere_kwargs)
            except Exception:
                if not allow_fallback:
                    raise
                self._cohere = None

    @property
    def backend_label(self) -> str:
        if self._cohere is not None:
            return self._cohere.backend_label
        resolved_local = self.local_model or os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
        return f"local:{resolved_local}"

    def _get_local(self) -> CrossEncoderReranker:
        if self._local is None:
            with self._local_lock:
                if self._local is None:
                    self._local = CrossEncoderReranker(model_name=self.local_model)
        return self._local

    def rerank(
        self,
        query: str,
        candidates: List[dict],
        parent_store: Dict[str, dict] | None = None,
        top_n: int = 5,
    ) -> List[dict]:
        if not candidates:
            return []

        if self._cohere is not None:
            try:
                return self._cohere.rerank(
                    query=query,
                    candidates=candidates,
                    parent_store=parent_store,
                    top_n=top_n,
                )
            except Exception as exc:
                if not self.allow_fallback:
                    raise
                print(f"[SmartReranker] Cohere failed ({exc}); falling back to local CrossEncoder.")

        return self._get_local().rerank(
            query=query,
            candidates=candidates,
            parent_store=parent_store,
            top_n=top_n,
        )
