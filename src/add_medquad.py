import sys
from collections import Counter

from datasets import load_dataset

from src.config import PROCESSED_DIR
from src.data_prep import clean_text, save_jsonl, split_into_chunks
from src.eval_answers import read_jsonl

SOURCE = "MedQuAD"


def build_medquad_passages():
    ds = load_dataset("lavita/MedQuAD", split="train")
    passages, per_site = [], Counter()
    for ex in ds:
        answer = clean_text(ex["answer"] or "")
        if len(answer) < 50:
            continue  # réponse retirée (droit d'auteur) ou trop courte
        question = clean_text(ex["question"] or "")
        focus = clean_text(ex["question_focus"] or "")
        url = ex["document_url"] or ""
        for i, chunk in enumerate(split_into_chunks(answer)):
            passages.append({
                "chunk_index": i,
                "text": f"{focus}: {chunk}" if focus else chunk,
                "question": question,
                "focus": focus,
                "source": SOURCE,
                "url": url,
                "site": ex["document_source"],
            })
        per_site[ex["document_source"]] += 1
    return passages, per_site


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    path = PROCESSED_DIR / "passages.jsonl"
    old = [p for p in read_jsonl(path) if p["source"] != SOURCE]
    new, per_site = build_medquad_passages()
    for i, p in enumerate(new, start=len(old)):
        p["passage_id"] = f"p{i:06d}"
    save_jsonl(old + new, path)

    print(f"Passages avant : {len(old)}")
    print(f"MedQuAD ajouté : {len(new)} passages")
    print(f"Total          : {len(old) + len(new)}")
    print("Réponses par site :", dict(per_site.most_common()))


if __name__ == "__main__":
    main()