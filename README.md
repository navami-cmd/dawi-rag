# Arabic RAG Assistant

A **hybrid retrieval-augmented generation (RAG)** system for **Arabic and English** documents, with a proper
**evaluation harness** and **MLOps packaging** (FastAPI, Docker, CI). Ask questions about a document set
(e.g. university regulations) and get grounded answers with the source passages.

> Built as a portfolio / degree project for a CS degree specializing in AI & ML.

## Why this project

- **Arabic-aware NLP**: custom normalization (diacritics, alef/yaa/taa-marbuta, Arabic-Indic digits) and light
  prefix stemming, so "الحضور" matches "حضور".
- **Hybrid retrieval**: BM25 (implemented from scratch) + multilingual dense embeddings (`multilingual-e5-small`
  with FAISS), fused with **Reciprocal Rank Fusion**.
- **Measured, not guessed**: Hit@k, Recall@k and MRR for `bm25`, `dense` and `hybrid`, so design choices are
  backed by numbers (ablation-ready).
- **Pluggable generator**: runs fully offline with an extractive answerer, or uses an LLM (Claude via the
  Anthropic API) with a grounded, cite-your-sources prompt.
- **Production-style**: REST API, tests, Docker image with a pre-built index, GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    D[.md / .txt docs] --> C[Sentence-aware chunking]
    C --> B[BM25 index]
    C --> E[Dense embeddings + FAISS]
    Q[Question] --> B
    Q --> E
    B --> F[RRF fusion]
    E --> F
    F --> G[Generator: extractive or LLM]
    G --> A[Answer + cited sources]
```

## Quickstart

```bash
git clone https://github.com/navami-cmd/dawi-rag.git && cd dawi-rag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dense,api,llm,dev]"      # use ".[api,dev]" for a light, BM25-only setup

make ingest        # build the index (downloads the embedding model the first time)
make serve         # chat UI at http://localhost:8000  (API docs at /docs)
make eval          # compare bm25 / dense / hybrid
make test
```

Ask a question:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "ما هي نسبة الحضور المطلوبة في كل مقرر؟", "k": 3, "mode": "hybrid"}'
```

Use an LLM for answer generation:

```bash
export GENERATOR=anthropic ANTHROPIC_API_KEY=sk-ant-...   # optional: ANTHROPIC_MODEL=...
```

Docker:

```bash
docker build -t arabic-rag . && docker run -p 8000:8000 arabic-rag
```

## Project layout

```
src/arabic_rag/
  arabic_text.py   normalization + tokenization
  chunking.py      sentence-aware chunking with overlap
  retrievers.py    BM25, dense (FAISS), reciprocal rank fusion
  generator.py     extractive + Anthropic generators
  pipeline.py      build / save / load / retrieve / ask
  evaluate.py      Hit@k, Recall@k, MRR
  api.py           FastAPI service (/health, /search, /ask)
tests/             unit + API tests      data/  sample corpus + eval set
Dockerfile         .github/workflows/ci.yml
```

## Evaluation

`make eval` prints metrics for every available retrieval mode and writes `results/metrics.json`.

| Mode   | MRR | Hit@1 | Hit@3 | Recall@3 |
|--------|-----|-------|-------|----------|
| bm25   | _fill in_ | | | |
| dense  | _fill in_ | | | |
| hybrid | _fill in_ | | | |

> **Important:** the bundled sample corpus has only 4 short documents (fictional rules written for the demo),
> so BM25 trivially scores ~1.0 on it. That proves the pipeline runs, **not** that it is good.
> For meaningful results, replace `data/docs/` with real documents (e.g. your university's public regulations,
> Kuwaiti legal texts, Arabic Wikipedia health pages), write 50–100+ questions in `data/eval/eval_set.jsonl`
> (include paraphrased and dialect-style questions), and report those numbers here.

## Ideas to extend (good for a report / thesis)

1. **Ablations**: chunk size (200/500/800), overlap, k, BM25 vs dense vs hybrid, with and without Arabic normalization.
2. **Reranking**: add a cross-encoder (e.g. `BAAI/bge-reranker-v2-m3`) and measure the gain.
3. **Answer-quality evaluation**: faithfulness / answer-relevance with an LLM-as-judge, plus a "no answer" test set
   to measure hallucination when the documents don't contain the answer.
4. **Fine-tune the embedder** on in-domain Arabic question–passage pairs.
5. **PDF ingestion** with OCR for scanned Arabic documents.
6. **Monitoring**: log latency, retrieval scores and user feedback; add Prometheus metrics.
7. **Dialect robustness**: evaluate on Gulf/Kuwaiti-dialect questions.

## License

MIT
