"""CLI: build and save the index.  python -m arabic_rag.ingest --docs data/docs --out index"""
import argparse
import logging

from .pipeline import RAGPipeline
from .retrievers import DEFAULT_MODEL


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--out", default="index")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-chars", type=int, default=500)
    p.add_argument("--no-dense", action="store_true", help="BM25 only (no model download)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    pipe = RAGPipeline.from_docs(a.docs, use_dense=not a.no_dense, max_chars=a.max_chars,
                                 model_name=a.model)
    pipe.save(a.out)
    print(f"Indexed {len(pipe.chunks)} chunks -> {a.out} (dense={'yes' if pipe.dense else 'no'})")


if __name__ == "__main__":
    main()
