import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


class QueryCache:
    """
    Config-scoped, TTL-enabled disk/memory cache for FinRAG responses.
    Keys include normalized query + active Qdrant path + embedding + reranker settings
    to prevent cross-index or wrong-period collisions.
    """

    def __init__(
        self,
        cache_path: str | Path = "data/cache/query_cache.json",
        ttl_seconds: int = 86400,
        max_entries: int = 200,
    ):
        self.cache_path = Path(cache_path)
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._load()

    @staticmethod
    def build_key(query: str, config: Dict[str, Any]) -> str:
        normalized_q = " ".join(query.strip().lower().split())
        payload = json.dumps({"q": normalized_q, "cfg": config}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = raw
        except Exception:
            self._entries = {}

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._entries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _evict_expired(self, now: float) -> None:
        expired = [
            k for k, v in self._entries.items()
            if now - v.get("timestamp", 0) > self.ttl_seconds
        ]
        for k in expired:
            del self._entries[k]

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            item = self._entries.get(key)
            if item is None:
                return None
            item["last_accessed"] = now
            return dict(item["response"])

    def set(self, key: str, response: Dict[str, Any]) -> None:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            if len(self._entries) >= self.max_entries and key not in self._entries:
                oldest_key = min(
                    self._entries.keys(),
                    key=lambda k: self._entries[k].get("last_accessed", 0),
                )
                del self._entries[oldest_key]
            self._entries[key] = {
                "timestamp": now,
                "last_accessed": now,
                "response": response,
            }
            self._save()

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            if self.cache_path.exists():
                self.cache_path.unlink()
            return count

    def size(self) -> int:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            return len(self._entries)
