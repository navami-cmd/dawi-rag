"""Sentence-aware chunking with overlap, plus a simple document loader."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    source: str
    text: str


_SPLIT = re.compile(r"(?<=[.!?؟۔])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    out = []
    for s in _SPLIT.split(text):
        s = s.strip()
        if not s:
            continue
        if s.startswith("#"):  # markdown heading -> its own short sentence
            s = s.lstrip("# ").strip()
            if s and s[-1] not in ".!?؟۔":
                s += "."
        out.append(s)
    return out


def chunk_text(text: str, source: str, max_chars: int = 500, overlap_sents: int = 1) -> list[Chunk]:
    sents = split_sentences(text)
    pieces: list[str] = []
    cur: list[str] = []
    length = 0
    for s in sents:
        if cur and length + len(s) > max_chars:
            pieces.append(" ".join(cur))
            cur = cur[-overlap_sents:] if overlap_sents else []
            length = sum(len(x) + 1 for x in cur)
        cur.append(s)
        length += len(s) + 1
    if cur:
        pieces.append(" ".join(cur))
    return [Chunk(id=f"{source}::{i}", source=source, text=p) for i, p in enumerate(pieces)]


def load_documents(docs_dir: str | Path, max_chars: int = 500, overlap_sents: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if path.suffix.lower() in {".txt", ".md"} and path.is_file():
            text = path.read_text(encoding="utf-8")
            chunks.extend(chunk_text(text, path.name, max_chars, overlap_sents))
    if not chunks:
        raise FileNotFoundError(f"No .txt/.md documents found in {docs_dir}")
    return chunks
