import json
import sys
import time
from collections import defaultdict

import numpy as np

from src.config import MIN_SCORE, PROCESSED_DIR, ROOT, TOP_K
from src.retriever import _resources, retrieve

RESULTS_DIR = ROOT / "results"
K_MAX = 10
DATASETS = [
    ("MedicationQA", "eval_medicationqa.jsonl"),
    ("PubMedQA", "eval_pubmedqa.jsonl"),
]


def read_jsonl(name):
    with open(PROCESSED_DIR / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def rank_of_gold(retrieved_positions, gold_positions):
    """Rang (à partir de 1) du premier passage correct, ou None."""
    for rank, pos in enumerate(retrieved_positions, start=1):
        if pos in gold_positions:
            return rank
    return None


def build_gold(passages, evals, dataset):
    """Pour chaque question : l'ensemble des positions de passages corrects."""
    by_url = defaultdict(set)
    by_question = defaultdict(set)
    for pos, p in enumerate(passages):
        by_url[p["url"]].add(pos)
        by_question[(p["source"], p["question"])].add(pos)

    gold = []
    for e in evals:
        if dataset == "PubMedQA":
            pubid = e["id"].split("_", 1)[1]
            gold.append(by_url.get(f"https://pubmed.ncbi.nlm.nih.gov/{pubid}/", set()))
        else:
            gold.append(by_question.get((dataset, e["question"]), set()))
    return gold


def evaluate(dataset, eval_file, limit=None):
    model, index, passages = _resources()
    evals = read_jsonl(eval_file)
    if limit:
        evals = evals[:limit]
    gold = build_gold(passages, evals, dataset)

    keep = [i for i, g in enumerate(gold) if g]
    questions = [evals[i]["question"] for i in keep]
    vectors = model.encode(
        questions, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")
    scores, ids = index.search(vectors, K_MAX)

    ranks = [rank_of_gold(ids[r].tolist(), gold[i]) for r, i in enumerate(keep)]

    def recall(k):
        return float(np.mean([r is not None and r <= k for r in ranks]))

    sample = questions[:30]
    t0 = time.perf_counter()
    for q in sample:
        retrieve(q)
    latency_ms = (time.perf_counter() - t0) / len(sample) * 1000

    return {
        "dataset": dataset,
        "n_questions": len(keep),
        "n_without_gold": len(evals) - len(keep),
        "recall@1": recall(1),
        f"recall@{TOP_K}": recall(TOP_K),
        f"recall@{K_MAX}": recall(K_MAX),
        "mrr": float(np.mean([1 / r if r else 0 for r in ranks])),
        "refused_wrongly": float(np.mean(scores[:, 0] < MIN_SCORE)),
        "latency_ms": latency_ms,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    results = [evaluate(name, file) for name, file in DATASETS]

    head = f"{'Jeu':<14}{'n':>5}{'R@1':>7}{f'R@{TOP_K}':>7}{f'R@{K_MAX}':>7}{'MRR':>7}{'Refus':>8}{'ms':>7}"
    print(f"\nSeuil de pertinence : {MIN_SCORE}\n")
    print(head)
    print("-" * len(head))
    for r in results:
        print(f"{r['dataset']:<14}{r['n_questions']:>5}{r['recall@1']:>7.2f}"
              f"{r[f'recall@{TOP_K}']:>7.2f}{r[f'recall@{K_MAX}']:>7.2f}"
              f"{r['mrr']:>7.2f}{r['refused_wrongly'] * 100:>7.0f}%{r['latency_ms']:>7.0f}")
        if r["n_without_gold"]:
            print(f"  ({r['n_without_gold']} question(s) ignorée(s) : passage de référence introuvable)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "retrieval_eval.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"min_score": MIN_SCORE, "top_k": TOP_K, "results": results},
                  f, indent=2, ensure_ascii=False)
    print(f"\nRésultats sauvegardés : {out}")


if __name__ == "__main__":
    main()