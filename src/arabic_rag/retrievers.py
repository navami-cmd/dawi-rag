"""Retrievers: BM25 (pure Python), dense (sentence-transformers + FAISS), and RRF fusion."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .arabic_text import tokenize

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25":
        docs = [tokenize(t) for t in texts]
        self.tf = [Counter(d) for d in docs]
        self.dl = [len(d) for d in docs]
        self.n = len(docs)
        self.avgdl = sum(self.dl) / max(self.n, 1)
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        return self

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = [0.0] * self.n
        for i, (tf, dl) in enumerate(zip(self.tf, self.dl)):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            out[i] = s
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        sc = self.scores(query)
        order = sorted(range(self.n), key=lambda i: sc[i], reverse=True)[:k]
        return [(i, sc[i]) for i in order if sc[i] > 0]


class DenseRetriever:
    """Multilingual bi-encoder + FAISS (falls back to NumPy if FAISS is missing)."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self._e5 = "e5" in model_name.lower()
        self.emb: np.ndarray | None = None
        self.index = None

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        if self._e5:
            texts = [f"{kind}: {t}" for t in texts]
        v = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return v.astype("float32")

    def fit(self, texts: list[str]) -> "DenseRetriever":
        return self.set_embeddings(self._encode(texts, "passage"))

    def set_embeddings(self, emb: np.ndarray) -> "DenseRetriever":
        self.emb = emb
        try:
            import faiss

            self.index = faiss.IndexFlatIP(emb.shape[1])
            self.index.add(emb)
        except ImportError:
            self.index = None
        return self

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        qv = self._encode([query], "query")
        k = min(k, len(self.emb))
        if self.index is not None:
            scores, ids = self.index.search(qv, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        sims = self.emb @ qv[0]
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]


def reciprocal_rank_fusion(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse several ranked lists: score(d) = sum 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
