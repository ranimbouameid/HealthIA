import json
import random
import sys

import numpy as np

from src.config import PROCESSED_DIR, MIN_SCORE
from src.retriever import retrieve

OFF_TOPIC = [
    "What is the best football team in the world?",
    "How do I bake sourdough bread?",
    "What is the capital of Australia?",
    "How do I change a flat tire?",
    "Who won the last Formula 1 championship?",
    "How do I learn to play the guitar?",
    "What is the cheapest flight to Paris?",
    "How does a bitcoin transaction work?",
]


def load_questions(name, n):
    with open(PROCESSED_DIR / name, encoding="utf-8") as f:
        qs = [json.loads(line)["question"] for line in f]
    random.Random(0).shuffle(qs)
    return qs[:n]


def top_scores(questions):
    return np.array([retrieve(q, k=1)[0]["score"] for q in questions])


def describe(label, scores):
    p5, p25, p50, p75, p95 = np.percentile(scores, [5, 25, 50, 75, 95])
    below = (scores < MIN_SCORE).mean() * 100
    print(f"{label:<26} n={len(scores):<4} min={scores.min():.2f} p5={p5:.2f} "
          f"p25={p25:.2f} med={p50:.2f} p75={p75:.2f} p95={p95:.2f} "
          f"max={scores.max():.2f}  sous seuil={below:.0f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Seuil actuel : {MIN_SCORE}\n")
    describe("Hors sujet", top_scores(OFF_TOPIC))
    describe("HealthSearchQA", top_scores(load_questions("eval_healthsearchqa.jsonl", 200)))
    describe("MedicationQA", top_scores(load_questions("eval_medicationqa.jsonl", 100)))
    describe("PubMedQA", top_scores(load_questions("eval_pubmedqa.jsonl", 100)))
    print("\nDétail des questions hors sujet :")
    for q, s in zip(OFF_TOPIC, top_scores(OFF_TOPIC)):
        print(f"  {s:.3f}  {q}")