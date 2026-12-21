import argparse
import json
import random
import sys
import time

from google.genai import errors

from src import eval_answers as ev
from src.config import MIN_SCORE, PROCESSED_DIR
from src.generator import build_context
from src.retriever import retrieve


def full_abstracts(found):
    """Remplace chaque morceau PubMed par l'abstract entier, sans doublon."""
    passages = ev.read_jsonl(PROCESSED_DIR / "passages.jsonl")
    result, seen = [], set()
    for p in found:
        url = p["url"]
        if not url.startswith("https://pubmed.ncbi.nlm.nih.gov/"):
            result.append(p)
        elif url not in seen:
            seen.add(url)
            text = " ".join(x["text"] for x in passages if x["url"] == url)
            result.append({**p, "text": text})
    return result


def run(path, skip, n, rpm):
    evals = ev.read_jsonl(PROCESSED_DIR / "eval_pubmedqa.jsonl")
    random.Random(0).shuffle(evals)  # même ordre que l'essai
    done = {r["id"] for r in ev.read_jsonl(path)}
    todo = [e for e in evals[skip:skip + n] if e["id"] not in done]
    print(f"{len(todo)} questions à faire.")
    for i, e in enumerate(todo, start=1):
        try:
            rec = ev.answer_one(e)  # sans RAG + RAG v1
            found = [p for p in retrieve(e["question"]) if p["score"] >= MIN_SCORE]
            if found:
                context = build_context(full_abstracts(found))
                raw = ev.ask_gemini(
                    f"PASSAGES:\n\n{context}\n\nQUESTION: {e['question']}", ev.SYSTEM_RAG)
                rec["rag_v2"] = {"pred": ev.parse_decision(raw), "raw": raw}
            else:
                rec["rag_v2"] = {"pred": "refused", "raw": ""}
        except errors.APIError as err:
            print(f"Arrêt : erreur API ({err.code}). Relancez la même commande plus tard.")
            return
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] label={rec['label']} v1={rec['rag']['pred']} "
              f"v2={rec['rag_v2']['pred']}")
        time.sleep(3 * 60 / rpm)  # 3 appels par question


def report(path):
    from scipy.stats import binomtest

    rows = ev.read_jsonl(path)
    if not rows:
        print("Aucun résultat.")
        return
    labels = [r["label"] for r in rows]
    n = len(rows)
    ok = {}
    print(f"Questions : {n}")
    for key, title in (("no_rag", "Sans RAG"), ("rag", "RAG v1"), ("rag_v2", "RAG v2")):
        preds = [r[key]["pred"] for r in rows]
        ok[key] = [p == l for p, l in zip(preds, labels)]
        k = sum(ok[key])
        lo, hi = ev.wilson(k, n)
        print(f"{title:<9} exactitude {k / n:.3f} IC95% [{lo:.3f}, {hi:.3f}] "
              f"macro-F1 {ev.macro_f1(labels, preds):.3f} maybe {preds.count('maybe')}")
    for other in ("rag", "no_rag"):
        a = sum(x and not y for x, y in zip(ok["rag_v2"], ok[other]))
        b = sum(y and not x for x, y in zip(ok["rag_v2"], ok[other]))
        p = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
        print(f"McNemar v2 contre {other} : {a} contre {b}, p = {p:.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["run", "report"])
    parser.add_argument("--skip", type=int, default=20)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--rpm", type=int, default=10)
    args = parser.parse_args()
    path = ev.RESULTS_DIR / f"pubmedqa_v2_skip{args.skip}.jsonl"
    if args.cmd == "run":
        run(path, args.skip, args.n, args.rpm)
    else:
        report(path)