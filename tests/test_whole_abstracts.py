import json

import src.pipeline as pipeline
from src.config import PROCESSED_DIR
from src.retriever import PUBMED_PREFIX, retrieve


def test_whole_abstracts_merges_chunks_of_the_same_article():
    with open(PROCESSED_DIR / "eval_pubmedqa.jsonl", encoding="utf-8") as f:
        question = json.loads(f.readline())["question"]
    chunks = retrieve(question)
    docs = retrieve(question, whole_abstracts=True)

    urls = [d["url"] for d in docs if d["url"].startswith(PUBMED_PREFIX)]
    assert len(urls) == len(set(urls))                      # un article = une seule entrée
    assert [d["rank"] for d in docs] == list(range(1, len(docs) + 1))
    assert len(docs) <= len(chunks)
    assert docs[0]["score"] == chunks[0]["score"]
    assert len(docs[0]["text"]) >= len(chunks[0]["text"])   # texte entier, pas moins


def test_pipeline_uses_whole_abstracts(monkeypatch):
    seen = {}

    def fake_retrieve(question, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
    pipeline.answer("anything")
    assert seen.get("whole_abstracts") is True