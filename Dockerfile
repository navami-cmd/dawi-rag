FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[dense,api,llm]"

COPY data ./data
# Bake the index (and the embedding model) into the image so startup is fast.
RUN python -m arabic_rag.ingest --docs data/docs --out index

ENV INDEX_DIR=index
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "arabic_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
