import pytest

import src.pipeline as pipeline
from src.generator import build_context


def test_context_is_numbered_and_has_sources():
    ctx = build_context([
        {"source": "PubMedQA", "url": "http://a", "text": "first passage"},
        {"source": "MedicationQA", "url": "http://b", "text": "second passage"},
    ])
    assert "[1] (source: PubMedQA | http://a)" in ctx
    assert "[2] (source: MedicationQA | http://b)" in ctx


def test_off_topic_question_does_not_call_gemini(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("Gemini ne doit pas être appelé")
    monkeypatch.setattr(pipeline, "generate", boom)
    r = pipeline.answer("What is the best football team in the world?")
    assert r["used_llm"] is False
    assert r["sources"] == []
    assert r["disclaimer"]


def test_only_relevant_passages_reach_gemini(monkeypatch):
    captured = {}

    def fake(question, passages, retries=3):
        captured["passages"] = passages
        return "fake answer [1]"

    monkeypatch.setattr(pipeline, "generate", fake)
    r = pipeline.answer("Does aspirin reduce the risk of heart disease?")
    assert r["used_llm"] is True
    assert all(p["score"] >= pipeline.MIN_SCORE for p in captured["passages"])
    assert len(r["sources"]) == len(captured["passages"])


def test_cited_flag_matches_citations(monkeypatch):
    monkeypatch.setattr(pipeline, "generate",
                        lambda q, p, retries=3: "Aspirin is used for X [1].")
    r = pipeline.answer("Does aspirin reduce the risk of heart disease?")
    assert r["sources"][0]["cited"] is True
    assert all(not s["cited"] for s in r["sources"][1:])


@pytest.mark.live
def test_live_gemini_answer():
    r = pipeline.answer("Does aspirin reduce the risk of heart disease?")
    assert r["used_llm"] is True
    assert len(r["answer"]) > 20
    assert r["sources"]
    assert r["disclaimer"]