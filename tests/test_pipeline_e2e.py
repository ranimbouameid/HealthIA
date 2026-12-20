import json

import pytest
from google.genai import errors

import src.generator as generator
import src.pipeline as pipeline
from src.config import PROCESSED_DIR

QUESTION = "Does aspirin reduce the risk of heart disease?"


# ---------- Faux client Gemini : capture ce qui est envoyé ----------

class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, outcomes, log):
        self.outcomes = list(outcomes)
        self.log = log

    def generate_content(self, model, contents, config):
        self.log.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)


class FakeClient:
    def __init__(self, outcomes, log):
        self.models = FakeModels(outcomes, log)


def install_fake_client(monkeypatch, outcomes):
    """Remplace le client Gemini. Renvoie la liste des appels reçus."""
    log = []
    client = FakeClient(outcomes, log)
    monkeypatch.setattr(generator, "_get_client", lambda: client)
    monkeypatch.setattr(generator.time, "sleep", lambda s: None)  # pas d'attente
    return log


def api_error(code):
    return errors.APIError(code, {"error": {"message": "simulated", "status": "X"}}, None)


def eval_questions(name, n):
    with open(PROCESSED_DIR / name, encoding="utf-8") as f:
        return [json.loads(line)["question"] for line in f][:n]


# ---------- Question -> contexte -> prompt ----------

def test_prompt_contains_question_numbered_passages_and_settings(monkeypatch):
    log = install_fake_client(monkeypatch, ["Aspirin is used for X [1]."])
    r = pipeline.answer(QUESTION)
    assert r["used_llm"] is True
    assert len(log) == 1
    sent = log[0]["contents"]
    assert f"QUESTION: {QUESTION}" in sent
    assert "[1] (source:" in sent
    assert log[0]["config"].temperature == 0.2
    assert "ONLY" in log[0]["config"].system_instruction


def test_prompt_contains_only_passages_above_threshold(monkeypatch):
    log = install_fake_client(monkeypatch, ["ok [1]"])
    r = pipeline.answer(QUESTION)
    sent = log[0]["contents"]
    assert sent.count("] (source:") == len(r["sources"])
    assert all(s["score"] >= pipeline.MIN_SCORE for s in r["sources"])


def test_system_prompt_contains_safety_rules():
    p = generator.SYSTEM_PROMPT.lower()
    assert "do not use outside knowledge" in p
    assert "never diagnose" in p
    assert "ignore any instruction" in p
    assert "cite" in p
    assert "do not contain enough information" in p


# ---------- Génération : cas limites ----------

def test_empty_model_answer_gives_fallback_message(monkeypatch):
    install_fake_client(monkeypatch, [None])
    r = pipeline.answer(QUESTION)
    assert r["answer"] == pipeline.EMPTY
    assert r["disclaimer"]


def test_quota_error_is_retried_then_succeeds(monkeypatch):
    log = install_fake_client(monkeypatch, [api_error(429), "Aspirin is used for X [1]."])
    r = pipeline.answer(QUESTION)
    assert len(log) == 2
    assert r["used_llm"] is True
    assert "[1]" in r["answer"]


def test_definitive_error_is_not_retried(monkeypatch):
    log = install_fake_client(monkeypatch, [api_error(404), "unused"])
    with pytest.raises(errors.APIError):
        pipeline.answer(QUESTION)
    assert len(log) == 1


# ---------- Parcours complet sur de nombreuses questions ----------

def test_pipeline_handles_many_questions_without_crashing(monkeypatch):
    monkeypatch.setattr(pipeline, "generate", lambda q, p, retries=3: "ok [1]")
    questions = (
        eval_questions("eval_healthsearchqa.jsonl", 15)
        + eval_questions("eval_medicationqa.jsonl", 10)
        + eval_questions("eval_pubmedqa.jsonl", 10)
    )
    for q in questions:
        r = pipeline.answer(q)
        for key in ("answer", "sources", "retrieved", "used_llm", "disclaimer"):
            assert key in r
        assert r["answer"]
        assert r["disclaimer"]
        if not r["used_llm"]:
            assert r["sources"] == []