import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

os.environ["USE_DENSE"] = "0"
os.environ["INDEX_DIR"] = "does-not-exist"
os.environ["DOCS_DIR"] = "data/docs"

from fastapi.testclient import TestClient  # noqa: E402

from arabic_rag.api import create_app  # noqa: E402


def test_health_ask_and_validation():
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/ask", json={"question": "What is the maximum credit load per semester?", "mode": "bm25"})
        assert r.status_code == 200 and "18" in r.json()["answer"]
        assert client.post("/ask", json={"question": "hi there", "mode": "nope"}).status_code == 422
        assert client.post("/ask", json={"question": "x"}).status_code == 422
