import json

from src.config import PROCESSED_DIR
from src.data_prep import split_into_chunks


def test_short_text_is_not_split():
    assert split_into_chunks("one two three") == ["one two three"]


def test_long_text_is_split_with_overlap():
    text = " ".join(f"w{i}" for i in range(400))
    chunks = split_into_chunks(text, max_words=150, overlap=30)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 150 for c in chunks)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]


def _read(name):
    path = PROCESSED_DIR / name
    assert path.exists(), "Lancez d'abord : python -m src.data_prep"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_passages_are_valid_and_from_both_sources():
    rows = _read("passages.jsonl")
    for key in ("passage_id", "text", "question", "source", "url"):
        assert key in rows[0]
    sources = {r["source"] for r in rows}
    assert {"PubMedQA", "MedicationQA"} <= sources
    assert all(len(r["text"]) > 0 for r in rows)


def test_pubmedqa_conclusions_are_not_in_corpus():
    corpus = " ".join(r["text"] for r in _read("passages.jsonl")[:200])
    evals = _read("eval_pubmedqa.jsonl")[:20]
    for e in evals:
        assert e["reference"] not in corpus


def test_healthsearchqa_has_no_reference():
    rows = _read("eval_healthsearchqa.jsonl")
    assert len(rows) > 1000
    assert all(r["reference"] is None for r in rows)