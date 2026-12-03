"""Retrieval evaluation: Hit@k, Recall@k and MRR for bm25 / dense / hybrid.

Eval file (JSONL): {"question": "...", "relevant_sources": ["file.md"]}
"""
import argparse
import json
from pathlib import Path

from .pipeline import MODES, RAGPipeline

KS = (1, 3, 5)


def ranked_sources(pipe: RAGPipeline, question: str, mode: str, depth: int) -> list[str]:
    seen: list[str] = []
    for h in pipe.retrieve(question, k=depth, mode=mode):
        if h.chunk.source not in seen:
            seen.append(h.chunk.source)
    return seen


def evaluate(pipe: RAGPipeline, rows: list[dict], mode: str) -> dict:
    hit = {k: 0.0 for k in KS}
    recall = {k: 0.0 for k in KS}
    mrr = 0.0
    for r in rows:
        rel = set(r["relevant_sources"])
        ranked = ranked_sources(pipe, r["question"], mode, depth=max(KS) * 3)
        first = next((i for i, s in enumerate(ranked, 1) if s in rel), None)
        mrr += 1 / first if first else 0.0
        for k in KS:
            top = set(ranked[:k])
            hit[k] += 1.0 if top & rel else 0.0
            recall[k] += len(top & rel) / len(rel)
    n = len(rows)
    out = {"n": n, "MRR": round(mrr / n, 3)}
    out.update({f"Hit@{k}": round(hit[k] / n, 3) for k in KS})
    out.update({f"Recall@{k}": round(recall[k] / n, 3) for k in KS})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--eval", default="data/eval/eval_set.jsonl")
    p.add_argument("--out", default="results/metrics.json")
    p.add_argument("--max-chars", type=int, default=500)
    p.add_argument("--no-dense", action="store_true")
    a = p.parse_args()

    rows = [json.loads(line) for line in Path(a.eval).read_text(encoding="utf-8").splitlines() if line.strip()]
    pipe = RAGPipeline.from_docs(a.docs, use_dense=not a.no_dense, max_chars=a.max_chars)
    modes = [m for m in MODES if m == "bm25" or pipe.dense is not None]
    results = {m: evaluate(pipe, rows, m) for m in modes}

    cols = ["MRR"] + [f"Hit@{k}" for k in KS] + [f"Recall@{k}" for k in KS]
    print(f"{'mode':<8}" + "".join(f"{c:>10}" for c in cols))
    for m, r in results.items():
        print(f"{m:<8}" + "".join(f"{r[c]:>10.3f}" for c in cols))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
