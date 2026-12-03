"""Answer generators. 'extractive' needs no LLM; 'anthropic' uses Claude via the API."""
from __future__ import annotations

import os

from .arabic_text import tokenize
from .chunking import split_sentences

SYSTEM_PROMPT = (
    "You are a careful assistant answering questions about university documents. "
    "Use ONLY the numbered context passages. Cite passages like [1], [2]. "
    "If the answer is not in the context, say you could not find it. "
    "Reply in the same language as the question."
)


class ExtractiveGenerator:
    """Returns the sentences from retrieved passages that best overlap the question."""

    def __init__(self, n_sentences: int = 2):
        self.n = n_sentences

    def generate(self, question: str, hits) -> str:
        q = set(tokenize(question))
        scored = []
        for h_i, h in enumerate(hits):
            for s in split_sentences(h.chunk.text):
                s = s.lstrip("# ").strip()
                if not s:
                    continue
                overlap = len(q & set(tokenize(s)))
                scored.append((overlap, -h_i, s))
        scored.sort(reverse=True)
        top = scored[0][0] if scored else 0
        best = [s for ov, _, s in scored[: self.n] if ov > 0 and (ov == top or ov > top / 2)]
        return " ".join(best) if best else "I could not find an answer in the documents."


class AnthropicGenerator:
    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def generate(self, question: str, hits) -> str:
        context = "\n\n".join(f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, 1))
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


def get_generator(name: str | None = None):
    name = (name or os.getenv("GENERATOR", "extractive")).lower()
    if name == "anthropic":
        return AnthropicGenerator()
    return ExtractiveGenerator()
