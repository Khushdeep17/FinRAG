import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from sentence_transformers import SentenceTransformer

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with",
}


def tokenize(text: str) -> List[str]:
    """Tokenize financial text while preserving acronyms and numeric codes (e.g., FY26, Q3, EBITDA)."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


class BGEEmbedder:
    """Dense embedder using BAAI/bge-m3 or BAAI/bge-large-en-v1.5 (1024-dim, L2-normalized)."""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        model_name = model_name or os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)

    def encode_passages(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 32,
        )
        return embeddings.tolist()

    def encode_query(self, query: str) -> List[float]:
        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()


class BM25SparseVectorizer:
    """
    Lightweight BM25-weighted sparse vectorizer for Qdrant native sparse vectors.
    Learns corpus vocabulary and IDF weights so exact financial acronyms/numbers match cleanly.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[int, float] = {}
        self.avg_doc_len: float = 1.0

    def fit(self, corpus: List[str]) -> "BM25SparseVectorizer":
        num_docs = len(corpus)
        if num_docs == 0:
            return self

        doc_freqs: Counter[str] = Counter()
        total_len = 0
        for doc in corpus:
            tokens = tokenize(doc)
            total_len += len(tokens)
            for token in set(tokens):
                doc_freqs[token] += 1

        self.avg_doc_len = max(1.0, total_len / num_docs)
        self.vocab = {token: idx for idx, token in enumerate(sorted(doc_freqs.keys()))}
        self.idf = {}
        for token, idx in self.vocab.items():
            df = doc_freqs[token]
            self.idf[idx] = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
        return self

    def transform_document(self, text: str) -> Tuple[List[int], List[float]]:
        tokens = tokenize(text)
        doc_len = len(tokens)
        if doc_len == 0:
            return [], []

        tf_counts = Counter(tokens)
        indices: List[int] = []
        values: List[float] = []
        for token, tf in tf_counts.items():
            idx = self.vocab.get(token)
            if idx is None:
                continue
            idf = self.idf.get(idx, 0.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
            weight = idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
            if weight > 0:
                indices.append(idx)
                values.append(float(weight))
        return indices, values

    def transform_query(self, query: str) -> Tuple[List[int], List[float]]:
        tokens = tokenize(query)
        tf_counts = Counter(tokens)
        indices: List[int] = []
        values: List[float] = []
        for token, tf in tf_counts.items():
            idx = self.vocab.get(token)
            if idx is None:
                continue
            idf = self.idf.get(idx, 0.0)
            if idf > 0:
                indices.append(idx)
                values.append(float(idf * tf))
        return indices, values

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "avg_doc_len": self.avg_doc_len,
            "vocab": self.vocab,
            "idf": {str(k): v for k, v in self.idf.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "BM25SparseVectorizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls(k1=payload["k1"], b=payload["b"])
        obj.avg_doc_len = payload["avg_doc_len"]
        obj.vocab = payload["vocab"]
        obj.idf = {int(k): v for k, v in payload["idf"].items()}
        return obj
