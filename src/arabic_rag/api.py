"""FastAPI service.  uvicorn arabic_rag.api:app --port 8000"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .pipeline import MODES, RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    k: int = Field(4, ge=1, le=10)
    mode: str = "hybrid"


def create_app() -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        index_dir = os.getenv("INDEX_DIR", "index")
        if (Path(index_dir) / "chunks.json").exists():
            state["pipe"] = RAGPipeline.load(index_dir)
        else:
            use_dense = os.getenv("USE_DENSE", "1") == "1"
            state["pipe"] = RAGPipeline.from_docs(os.getenv("DOCS_DIR", "data/docs"), use_dense=use_dense)
        yield
        state.clear()

    app = FastAPI(title="Arabic RAG Assistant", version="0.1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        pipe = state.get("pipe")
        return {"status": "ok", "chunks": len(pipe.chunks) if pipe else 0,
                "dense": bool(pipe and pipe.dense)}

    def _check(mode: str):
        if mode not in MODES:
            raise HTTPException(422, f"mode must be one of {list(MODES)}")

    @app.post("/search")
    def search(req: AskRequest):
        _check(req.mode)
        hits = state["pipe"].retrieve(req.question, req.k, req.mode)
        return [{"source": h.chunk.source, "score": round(h.score, 4), "text": h.chunk.text} for h in hits]

    @app.post("/ask")
    def ask(req: AskRequest):
        _check(req.mode)
        return state["pipe"].ask(req.question, req.k, req.mode)

    return app


app = create_app()
