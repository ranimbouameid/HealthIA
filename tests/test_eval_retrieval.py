from src.eval_retrieval import evaluate, rank_of_gold

MAX_MISSING_SHARE = 0.20  # au-delà, la correspondance question/passage est probablement cassée


def test_rank_of_gold():
    assert rank_of_gold([5, 9, 2], {9}) == 2
    assert rank_of_gold([5, 9, 2], {7}) is None


def test_gold_passages_are_found_for_both_datasets():
    for name, file in (("MedicationQA", "eval_medicationqa.jsonl"),
                       ("PubMedQA", "eval_pubmedqa.jsonl")):
        r = evaluate(name, file, limit=60)
        total = r["n_questions"] + r["n_without_gold"]
        assert r["n_questions"] > 0, name
        assert r["n_without_gold"] <= MAX_MISSING_SHARE * total, (
            f"{name} : {r['n_without_gold']} questions sur {total} sans passage de référence"
        )
        assert 0 <= r["recall@1"] <= r["recall@4"] <= r["recall@10"] <= 1
        assert 0 <= r["mrr"] <= 1