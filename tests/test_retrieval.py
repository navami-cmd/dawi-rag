import json
from pathlib import Path

from arabic_rag.arabic_text import normalize
from arabic_rag.evaluate import evaluate
from arabic_rag.pipeline import RAGPipeline
from arabic_rag.retrievers import reciprocal_rank_fusion


def _pipe():
    return RAGPipeline.from_docs("data/docs", use_dense=False)


def test_bm25_finds_right_document_arabic():
    hits = _pipe().retrieve("ما هو الحد الأدنى لاجتياز المقرر؟", k=1, mode="bm25")
    assert hits[0].chunk.source == "grading_ar.md"


def test_bm25_finds_right_document_english():
    hits = _pipe().retrieve("How much is the late registration fee?", k=1, mode="bm25")
    assert hits[0].chunk.source == "registration_en.md"


def test_rrf_prefers_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([[(1, 0), (2, 0), (3, 0)], [(2, 0), (1, 0), (4, 0)]])
    assert {fused[0][0], fused[1][0]} == {1, 2}


def test_dense_mode_falls_back_to_bm25_without_model():
    assert len(_pipe().retrieve("registration", k=2, mode="hybrid")) >= 1


def test_eval_set_quality_floor():
    rows = [json.loads(line) for line in Path("data/eval/eval_set.jsonl").read_text(encoding="utf-8").splitlines()]
    m = evaluate(_pipe(), rows, "bm25")
    assert m["Hit@3"] >= 0.8


def test_ask_returns_sources_and_answer():
    out = _pipe().ask("كم ساعة معتمدة للتخرج؟", k=2, mode="bm25")
    assert out["sources"] and "120" in normalize(out["answer"])


def test_save_and_load_roundtrip(tmp_path):
    p = _pipe()
    p.save(tmp_path)
    q = RAGPipeline.load(tmp_path)
    assert [c.id for c in q.chunks] == [c.id for c in p.chunks]
