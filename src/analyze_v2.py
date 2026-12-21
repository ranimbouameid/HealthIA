import sys
from collections import defaultdict

from scipy.stats import binomtest

from src import eval_answers as ev
from src.config import PROCESSED_DIR, ROOT

RESULT_FILE = ROOT / "results" / "pubmedqa_v2_skip20.jsonl"
PUBMED = "https://pubmed.ncbi.nlm.nih.gov/"


def context_differs(passage_ids, by_id, chunks_per_url):
    """Vrai si la v1 a reçu un abstract PubMed incomplet (la v2 envoie alors un autre contexte)."""
    got = defaultdict(int)
    for pid in passage_ids:
        url = by_id[pid]["url"]
        if url.startswith(PUBMED):
            got[url] += 1
    return any(n < chunks_per_url[url] for url, n in got.items())


def mcnemar(a_ok, b_ok):
    only_a = sum(x and not y for x, y in zip(a_ok, b_ok))
    only_b = sum(y and not x for x, y in zip(a_ok, b_ok))
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    passages = ev.read_jsonl(PROCESSED_DIR / "passages.jsonl")
    by_id = {p["passage_id"]: p for p in passages}
    chunks_per_url = defaultdict(int)
    for p in passages:
        chunks_per_url[p["url"]] += 1

    rows = ev.read_jsonl(RESULT_FILE)
    ok = {k: [r[k]["pred"] == r["label"] for r in rows] for k in ("no_rag", "rag", "rag_v2")}
    n = len(rows)
    print(f"Questions : {n}\n\nComparaisons (A seul correct | B seul correct | p) :")
    for a, b in (("rag", "no_rag"), ("rag_v2", "no_rag"), ("rag_v2", "rag")):
        x, y, p = mcnemar(ok[a], ok[b])
        print(f"  {a} contre {b} : {x} | {y} | p = {p:.3f}")

    diff = [context_differs(r["rag"]["passage_ids"], by_id, chunks_per_url) for r in rows]
    print("\nv1 contre v2 selon que le contexte envoyé était différent ou identique :")
    for name, flag in (("contexte IDENTIQUE (écarts = hasard)", False),
                       ("contexte DIFFÉRENT (abstract coupé en v1)", True)):
        idx = [i for i, d in enumerate(diff) if d == flag]
        if not idx:
            continue
        v1 = [ok["rag"][i] for i in idx]
        v2 = [ok["rag_v2"][i] for i in idx]
        x, y, p = mcnemar(v2, v1)
        print(f"  {name} : n={len(idx)}  v1={sum(v1) / len(idx):.2f}  "
              f"v2={sum(v2) / len(idx):.2f}  v2 seul correct={x}  v1 seul correct={y}  p={p:.3f}")


if __name__ == "__main__":
    main()