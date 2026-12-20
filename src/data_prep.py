import json
import re

import pandas as pd
from datasets import load_dataset

from src.config import RAW_DIR, PROCESSED_DIR

MAX_WORDS = 150
OVERLAP = 30


# ---------- Outils généraux ----------

def clean_text(text):
    """Réduit les espaces et retours à la ligne multiples à un seul espace."""
    return re.sub(r"\s+", " ", str(text)).strip()


def split_into_chunks(text, max_words=MAX_WORDS, overlap=OVERLAP):
    """Découpe un texte en morceaux de max_words mots, avec chevauchement."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def _s(value):
    """Valeur vide -> texte vide (évite les erreurs à l'écriture JSON)."""
    return "" if value is None or pd.isna(value) else str(value)


def find_col(df, keyword, required=True):
    """Trouve une colonne par son nom (exact d'abord, puis 'contient')."""
    for c in df.columns:
        if c.lower() == keyword:
            return c
    for c in df.columns:
        if keyword in c.lower():
            return c
    if required:
        raise KeyError(f"Colonne '{keyword}' introuvable dans {list(df.columns)}")
    return None


def add_passages(passages, text, question, focus, source, url):
    """Découpe un texte et ajoute chaque morceau à la liste des passages."""
    if len(text) < 50:
        return
    for i, chunk in enumerate(split_into_chunks(text)):
        passages.append({
            "chunk_index": i,
            "text": chunk,
            "question": question,
            "focus": focus,
            "source": source,
            "url": url,
        })


def save_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------- PubMedQA ----------

def prepare_pubmedqa():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    ds.to_parquet(str(RAW_DIR / "pubmedqa_labeled.parquet"))

    passages, evals = [], []
    for ex in ds:
        question = clean_text(ex["question"])
        abstract = clean_text(" ".join(ex["context"]["contexts"]))
        url = f"https://pubmed.ncbi.nlm.nih.gov/{ex['pubid']}/"
        # Corpus : uniquement l'abstract (sans la conclusion)
        add_passages(passages, abstract, question, "", "PubMedQA", url)
        # Évaluation : la conclusion et le label restent ici
        evals.append({
            "id": f"pubmedqa_{ex['pubid']}",
            "question": question,
            "label": ex["final_decision"],
            "reference": clean_text(ex["long_answer"]),
        })
    return passages, evals


# ---------- MedicationQA ----------

def prepare_medicationqa():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("truehealth/medicationqa", split="train")
    ds.to_parquet(str(RAW_DIR / "medicationqa.parquet"))
    df = ds.to_pandas()
    print("Colonnes MedicationQA :", list(df.columns))

    q_col = find_col(df, "question")
    a_col = find_col(df, "answer")
    f_col = find_col(df, "focus", required=False)
    u_col = find_col(df, "url", required=False)

    df = df.dropna(subset=[q_col, a_col])
    passages, evals = [], []
    for i, row in enumerate(df.to_dict("records")):
        question = clean_text(row[q_col])
        answer = clean_text(row[a_col])
        focus = _s(row[f_col]) if f_col else ""
        url = _s(row[u_col]) if u_col else ""
        add_passages(passages, answer, question, focus, "MedicationQA", url)
        evals.append({
            "id": f"medicationqa_{i}",
            "question": question,
            "label": None,
            "reference": answer,
        })
    return passages, evals


# ---------- HealthSearchQA (questions seules) ----------

def prepare_healthsearchqa():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("katielink/healthsearchqa", "all_data", split="train")
    ds.to_parquet(str(RAW_DIR / "healthsearchqa.parquet"))
    df = ds.to_pandas()
    q_col = find_col(df, "question")
    df = df.dropna(subset=[q_col]).drop_duplicates(subset=[q_col])
    return [
        {"id": f"healthsearchqa_{i}", "question": clean_text(q),
         "label": None, "reference": None}
        for i, q in enumerate(df[q_col])
    ]


# ---------- Programme principal ----------

def main():
    p1, e1 = prepare_pubmedqa()
    print(f"PubMedQA       : {len(e1)} questions, {len(p1)} passages")

    p2, e2 = prepare_medicationqa()
    print(f"MedicationQA   : {len(e2)} questions, {len(p2)} passages")

    e3 = prepare_healthsearchqa()
    print(f"HealthSearchQA : {len(e3)} questions (sans réponses)")

    passages = p1 + p2
    for i, p in enumerate(passages):
        p["passage_id"] = f"p{i:06d}"

    save_jsonl(passages, PROCESSED_DIR / "passages.jsonl")
    save_jsonl(e1, PROCESSED_DIR / "eval_pubmedqa.jsonl")
    save_jsonl(e2, PROCESSED_DIR / "eval_medicationqa.jsonl")
    save_jsonl(e3, PROCESSED_DIR / "eval_healthsearchqa.jsonl")
    print(f"Corpus total   : {len(passages)} passages -> {PROCESSED_DIR}")


if __name__ == "__main__":
    main()