import json
import sys
from collections import defaultdict

from src.config import PROCESSED_DIR, ROOT

sys.stdout.reconfigure(encoding="utf-8")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


passages = read_jsonl(PROCESSED_DIR / "passages.jsonl")
by_id = {p["passage_id"]: p for p in passages}
chunks_per_url = defaultdict(int)
for p in passages:
    chunks_per_url[p["url"]] += 1

rows = read_jsonl(ROOT / "results" / "pubmedqa_eval.jsonl")
print(f"{'question':<18}{'label':<8}{'RAG':<8}passages de l'abstract correct dans le contexte")
partial_maybe = full_maybe = 0
for r in rows:
    pubid = r["id"].split("_", 1)[1]
    url = f"https://pubmed.ncbi.nlm.nih.gov/{pubid}/"
    total = chunks_per_url[url]
    got = sum(1 for pid in r["rag"]["passage_ids"] if by_id[pid]["url"] == url)
    flag = ""
    if r["rag"]["pred"] == "maybe" and r["label"] != "maybe":
        if got < total:
            partial_maybe += 1
            flag = "  <- abstract incomplet"
        else:
            full_maybe += 1
            flag = "  <- abstract complet"
    print(f"{r['id']:<18}{r['label']:<8}{str(r['rag']['pred']):<8}{got}/{total}{flag}")

print(f"\n'maybe' à tort avec abstract incomplet : {partial_maybe}")
print(f"'maybe' à tort avec abstract complet   : {full_maybe}")