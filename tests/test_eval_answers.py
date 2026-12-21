import json

import src.eval_answers as ev


def test_parse_decision():
    assert ev.parse_decision("yes\nBecause [1].") == "yes"
    assert ev.parse_decision("No.\nThe study found nothing.") == "no"
    assert ev.parse_decision("**Maybe**") == "maybe"
    assert ev.parse_decision("I cannot tell") is None
    assert ev.parse_decision("") is None
    assert ev.parse_decision(None) is None


def test_wilson_interval_is_sensible():
    lo, hi = ev.wilson(50, 100)
    assert lo < 0.5 < hi
    assert 0 <= lo and hi <= 1
    assert ev.wilson(0, 0) == (0.0, 0.0)


def test_macro_f1_perfect_and_wrong():
    labels = ["yes", "no", "maybe", "yes"]
    assert ev.macro_f1(labels, labels) == 1.0
    assert ev.macro_f1(labels, ["no", "maybe", "yes", "no"]) == 0.0


def test_run_saves_results_and_resumes_without_duplicates(monkeypatch, tmp_path):
    calls = []

    def fake_ask(contents, system, retries=4):
        calls.append(1)
        return "yes\nBecause of [1]."

    monkeypatch.setattr(ev, "ask_gemini", fake_ask)
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)

    ev.run(n=3, rpm=1000)
    path = tmp_path / ev.RESULTS_FILE
    first = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(first) == 3
    assert all("label" in r and "no_rag" in r and "rag" in r for r in first)

    calls.clear()
    ev.run(n=5, rpm=1000)
    second = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert len(second) == 5
    assert len({r["id"] for r in second}) == 5  # aucun doublon
    assert len(calls) <= 4  # seules 2 nouvelles questions (1 ou 2 appels chacune)