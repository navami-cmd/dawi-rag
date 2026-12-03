.PHONY: install ingest serve eval test lint docker
install:
	pip install -e ".[dense,api,llm,dev]"
ingest:
	python -m arabic_rag.ingest --docs data/docs --out index
serve:
	uvicorn arabic_rag.api:app --reload --port 8000
eval:
	python -m arabic_rag.evaluate --docs data/docs --eval data/eval/eval_set.jsonl
test:
	pytest -q
lint:
	ruff check src tests
docker:
	docker build -t arabic-rag . && docker run -p 8000:8000 arabic-rag
