import json

from src.config import PROCESSED_DIR, TOP_K
from src.retriever import retrieve


def test_retrieve_returns_sorted_results_with_metadata():
    results = retrieve("What are the symptoms of migraine?")
    assert len(results) == TOP_K
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    for key in ("rank", "score", "text", "source", "url", "passage_id"):
        assert key in results[0]


def test_k_parameter_is_respected():
    assert len(retrieve("high blood pressure treatment", k=2)) == 2


def test_on_topic_question_scores_higher_than_off_topic():
    with open(PROCESSED_DIR / "eval_medicationqa.jsonl", encoding="utf-8") as f:
        on_topic = json.loads(f.readline())["question"]
    off_topic = "How do I bake sourdough bread at home?"
    assert retrieve(on_topic)[0]["score"] > retrieve(off_topic)[0]["score"]


def test_source_filter_keeps_only_requested_source():
    results = retrieve("Does aspirin reduce the risk of heart disease?",
                       sources=["PubMedQA"])
    assert len(results) == TOP_K
    assert all(r["source"] == "PubMedQA" for r in results)
    assert [r["rank"] for r in results] == list(range(1, TOP_K + 1))