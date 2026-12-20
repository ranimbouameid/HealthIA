import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import PROCESSED_DIR, INDEX_DIR, EMBEDDING_MODEL

BATCH_SIZE = 64
INDEX_PATH = INDEX_DIR / "passages.faiss"
META_PATH = INDEX_DIR / "meta.json"


def load_passages():
    """Lit tous les passages. L'ordre du fichier = l'ordre dans l'index."""
    with open(PROCESSED_DIR / "passages.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def text_for_embedding(passage):
    """Texte envoyé au modèle. On ajoute le médicament (focus) s'il existe."""
    if passage.get("focus"):
        return f"{passage['focus']}. {passage['text']}"
    return passage["text"]


def build_index():
    passages = load_passages()
    texts = [text_for_embedding(p) for p in passages]
    print(f"{len(texts)} passages à encoder avec {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    # Contrôle : combien de passages dépassent la longueur lue par le modèle ?
    lengths = [len(model.tokenizer.encode(t)) for t in texts]
    too_long = sum(1 for n in lengths if n > model.max_seq_length)
    print(f"Longueur max lue par le modèle : {model.max_seq_length} tokens")
    print(f"Passages plus longs (tronqués) : {too_long} sur {len(texts)}")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    meta = {
        "model": EMBEDDING_MODEL,
        "num_passages": len(passages),
        "dimension": int(embeddings.shape[1]),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Index sauvegardé : {INDEX_PATH}")
    print(f"Vecteurs : {index.ntotal}, dimension : {embeddings.shape[1]}")
    return index


def load_index():
    """Recharge l'index et vérifie qu'il correspond au modèle de la config."""
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    if meta["model"] != EMBEDDING_MODEL:
        raise ValueError(
            f"L'index a été construit avec {meta['model']}, "
            f"mais la config utilise {EMBEDDING_MODEL}. "
            "Relancez : python -m src.embeddings"
        )
    return faiss.read_index(str(INDEX_PATH))


if __name__ == "__main__":
    build_index()