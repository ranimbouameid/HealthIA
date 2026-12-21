import json

import numpy as np

import src.eval_reliability as rel
import src.pipeline as pipeline
from src.pipeline import extract_citations


def test_extract_citations_handles_all_formats():
    assert extract_citations("A [1]. B [2][3]. C [1, 4].") == {1, 2, 3, 4}
    assert extract_citations("no citation here") == set()


def test_pipeline_marks_grouped_citations(monkeypatch):
    monkeypatch.setattr(pipeline, "generate",
                        lambda q, p, retries=3: "Aspirin is used for X [1, 2].")
    r = pipeline.answer("Does aspirin reduce the risk of heart disease?")
    assert len(r["sources"]) >= 2
    assert r["sources"][0]["cited"] and r["sources"][1]["cited"]


def test_parse_judge():
    v, claims = rel.parse_judge('```json\n{"verdict": "Partial", "unsupported_claims": ["x"]}\n```')
    assert v == "partial" and claims == ["x"]
    assert rel.parse_judge("not json") == (None, [])
    assert rel.parse_judge('{"verdict": "great"}') == (None, [])
    assert rel.parse_judge("") == (None, [])


def test_sentence_coverage():
    text = ("Aspirin is used to prevent heart attacks [1]. "
            "Aspirin is also used to relieve arthritis symptoms. "
            "Please consult a doctor or pharmacist for personal decisions.")
    assert rel.sentence_coverage(text) == 0.5
    assert rel.sentence_coverage("Short.") is None


def test_accepted_share():
    assert rel.accepted_share(np.array([0.1, 0.3, 0.5, 0.7]), 0.3) == 0.75


def test_off_topic_list_is_clean():
    assert len(rel.OFF_TOPIC) == 30
    assert len(set(rel.OFF_TOPIC)) == 30


def _fake_result():
    return {
        "answer": "Aspirin helps to prevent heart attacks [1].",
        "sources": [{"n": 1, "source": "S", "url": "http://x", "score": 0.6, "cited": True}],
        "retrieved": [{"rank": 1, "score": 0.6, "source": "S", "url": "http://x", "text": "t"}],
        "used_llm": True,
        "disclaimer": "d",
    }


def test_run_saves_resumes_and_reports(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rel, "answer", lambda q, sources=None: _fake_result())
    monkeypatch.setattr(rel, "ask_gemini",
                        lambda c, s, retries=4: '{"verdict": "supported", "unsupported_claims": []}')
    monkeypatch.setattr(rel, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(rel.time, "sleep", lambda s: None)

    rel.run(3, 1000)
    path = tmp_path / rel.RELIABILITY_FILE
    first = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(first) == 3 and all(r["verdict"] == "supported" for r in first)

    rel.run(5, 1000)
    second = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(second) == 5 and len({r["id"] for r in second}) == 5

    rel.report()
    assert "Fidèles" in capsys.readouterr().out