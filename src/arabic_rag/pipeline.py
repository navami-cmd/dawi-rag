"""End-to-end RAG pipeline: build/save/load an index, retrieve, and answer."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, load_documents
from .generator import get_generator
from .retrievers import DEFAULT_MODEL, BM25, DenseRetriever, reciprocal_rank_fusion

log = logging.getLogger(__name__)
MODES = ("bm25", "dense", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    score: float


class RAGPipeline:
    def __init__(self, chunks: list[Chunk], bm25: BM25, dense: DenseRetriever | None = None,
                 generator=None, model_name: str = DEFAULT_MODEL):
        self.chunks, self.bm25, self.dense = chunks, bm25, dense
        self.generator = generator or get_generator()
        self.model_name = model_name

    # ---- building / persistence -------------------------------------------------
    @classmethod
    def build(cls, chunks: list[Chunk], use_dense: bool = True, model_name: str = DEFAULT_MODEL,
              generator=None) -> "RAGPipeline":
        texts = [c.text for c in chunks]
        bm25 = BM25().fit(texts)
        dense = None
        if use_dense:
            try:
                dense = DenseRetriever(model_name).fit(texts)
            except ImportError:
                log.warning("sentence-transformers/faiss not installed; using BM25 only. "
                            "Install with: pip install -e '.[dense]'")
        return cls(chunks, bm25, dense, generator, model_name)

    @classmethod
    def from_docs(cls, docs_dir: str, use_dense: bool = True, max_chars: int = 500, **kw) -> "RAGPipeline":
        return cls.build(load_documents(docs_dir, max_chars), use_dense=use_dense, **kw)

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({"model": self.model_name,
                                                   "has_dense": self.dense is not None}))
        if self.dense is not None:
            np.save(out / "embeddings.npy", self.dense.emb)

    @classmethod
    def load(cls, index_dir: str | Path, generator=None) -> "RAGPipeline":
        d = Path(index_dir)
        chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        meta = json.loads((d / "meta.json").read_text())
        bm25 = BM25().fit([c.text for c in chunks])
        dense = None
        if meta.get("has_dense") and (d / "embeddings.npy").exists():
            try:
                dense = DenseRetriever(meta["model"]).set_embeddings(np.load(d / "embeddings.npy"))
            except ImportError:
                log.warning("Dense index found but sentence-transformers is missing; BM25 only.")
        return cls(chunks, bm25, dense, generator, meta["model"])

    # ---- retrieval & answering --------------------------------------------------
    def retrieve(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.dense is None and mode != "bm25":
            mode = "bm25"
        pool = max(k * 3, 10)
        if mode == "bm25":
            ranked = self.bm25.search(query, k)
        elif mode == "dense":
            ranked = self.dense.search(query, k)
        else:
            ranked = reciprocal_rank_fusion(
                [self.bm25.search(query, pool), self.dense.search(query, pool)])[:k]
        return [Hit(self.chunks[i], float(s)) for i, s in ranked]

    def ask(self, question: str, k: int = 4, mode: str = "hybrid") -> dict:
        hits = self.retrieve(question, k, mode)
        answer = (self.generator.generate(question, hits) if hits
                  else "I could not find an answer in the documents.")
        return {
            "answer": answer,
            "sources": [{"source": h.chunk.source, "chunk_id": h.chunk.id,
                         "score": round(h.score, 4), "text": h.chunk.text} for h in hits],
        }
