import json
import random
import sys
import time

import numpy as np
from google.genai import errors

from src.config import INDEX_DIR, MIN_SCORE, PROCESSED_DIR, ROOT
from src.eval_answers import read_jsonl
from src.generator import build_context, generate
from src.retriever import retrieve

RESULTS_DIR = ROOT / "results"


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max())}


def file_mb(path):
    return path.stat().st_size / 1e6


def sample_questions(n, seed=3):
    qs = [r["question"] for r in read_jsonl(PROCESSED_DIR / "eval_healthsearchqa.jsonl")]
    random.Random(seed).shuffle(qs)
    return qs[:n]


def main(n_search=200, n_full=30, rpm=10):
    sys.stdout.reconfigure(encoding="utf-8")
    out = {}

    # 1. Taille de l'index et du corpus
    out["index_mb"] = file_mb(INDEX_DIR / "passages.faiss")
    out["passages_mb"] = file_mb(PROCESSED_DIR / "passages.jsonl")
    print(f"Index FAISS : {out['index_mb']:.1f} Mo | passages.jsonl : {out['passages_mb']:.1f} Mo")

    # 2. Démarrage à froid : chargement du modèle, de l'index et des passages
    t0 = time.perf_counter()
    retrieve("warmup")
    out["cold_start_s"] = time.perf_counter() - t0
    print(f"Démarrage à froid : {out['cold_start_s']:.1f} s")

    # 3. Recherche seule (aucun appel Gemini)
    times = []
    for q in sample_questions(n_search):
        t = time.perf_counter()
        retrieve(q, whole_abstracts=True)
        times.append((time.perf_counter() - t) * 1000)
    s = summarize(times)
    out["retrieval_ms"] = s
    print(f"Recherche seule ({s['n']} questions) : médiane {s['median']:.0f} ms, "
          f"90e centile {s['p90']:.0f} ms, max {s['max']:.0f} ms")

    # 4. Parcours complet avec Gemini
    rows = []
    for q in sample_questions(n_full, seed=4):
        t = time.perf_counter()
        retrieved = retrieve(q, whole_abstracts=True)
        retrieval_s = time.perf_counter() - t
        relevant = [p for p in retrieved if p["score"] >= MIN_SCORE]
        row = {"retrieval_s": retrieval_s, "gemini_s": 0.0, "context_chars": 0,
               "answer_chars": 0, "n_passages": len(relevant), "called": False}
        if relevant:
            context = build_context(relevant)
            t = time.perf_counter()
            try:
                text = generate(q, relevant)
            except errors.APIError as err:
                print(f"Arrêt : erreur API ({err.code}). Résultats partiels conservés.")
                break
            row.update(gemini_s=time.perf_counter() - t, context_chars=len(context),
                       answer_chars=len(text), called=True)
            time.sleep(60 / rpm)  # hors chronomètre
        rows.append(row)

    called = [r for r in rows if r["called"]]
    out["full"] = {"n": len(rows), "gemini_calls": len(called)}
    print(f"\nParcours complet : {len(rows)} questions, {len(called)} appels Gemini "
          f"({len(called) / len(rows):.0%})")
    if called:
        total = [r["retrieval_s"] + r["gemini_s"] for r in called]
        share = [r["gemini_s"] / (r["retrieval_s"] + r["gemini_s"]) for r in called]
        st, sg = summarize(total), summarize([r["gemini_s"] for r in called])
        ctx = summarize([r["context_chars"] for r in called])
        out["full"].update(total_s=st, gemini_s=sg, gemini_share_median=float(np.median(share)),
                           context_chars=ctx,
                           passages_mean=float(np.mean([r["n_passages"] for r in called])))
        print(f"  Temps total   : médiane {st['median']:.1f} s, 90e centile {st['p90']:.1f} s, max {st['max']:.1f} s")
        print(f"  Dont Gemini   : médiane {sg['median']:.1f} s ({np.median(share):.0%} du temps total)")
        print(f"  Contexte envoyé : médiane {ctx['median']:.0f} caractères "
              f"(environ {ctx['median'] / 4:.0f} tokens, estimation grossière), "
              f"max {ctx['max']:.0f}")
        print(f"  Passages par question (en moyenne) : {out['full']['passages_mean']:.1f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "performance.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSauvegardé : {RESULTS_DIR / 'performance.json'}")


if __name__ == "__main__":
    main()