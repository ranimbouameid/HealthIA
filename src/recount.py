import sys
from collections import Counter

from src.config import ROOT
from src.eval_answers import read_jsonl
from src.pipeline import is_abstention


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    name = sys.argv[1] if len(sys.argv) > 1 else "reliability_eval.jsonl"
    rows = read_jsonl(ROOT / "results" / name)
    used = [r for r in rows if r["used_llm"]]
    print(f"{len(rows)} questions, {len(used)} traitées par Gemini\n")

    table = Counter(
        (str(r["verdict"]), "abstention" if is_abstention(r["answer"]) else "contenu")
        for r in used
    )
    print("Verdict du juge x détection automatique (première phrase) :")
    for (verdict, kind), n in sorted(table.items()):
        print(f"  juge={verdict:<12} réponse={kind:<11} {n}")

    content = [r for r in used if not is_abstention(r["answer"])]
    print(f"\nRéponses qui apportent du contenu : {len(content)} sur {len(rows)} "
          f"({len(content) / len(rows):.0%})")
    print("\nÀ LIRE À LA MAIN :")
    for r in content:
        print("=" * 70)
        print("Q :", r["question"])
        print(r["answer"][:600], "\n")


if __name__ == "__main__":
    main()