import sys
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, TOP_K
from src.embeddings import load_index, load_passages


@lru_cache(maxsize=1)
def _resources():
    """Charge le modèle, l'index et les passages une seule fois."""
    return SentenceTransformer(EMBEDDING_MODEL), load_index(), load_passages()


def retrieve(question, k=TOP_K, sources=None):
    """Renvoie les k passages les plus proches, du meilleur au moins bon.

    sources : liste de noms de jeux de données autorisés (None = tous).
    """
    model, index, passages = _resources()
    query = model.encode([question], normalize_embeddings=True).astype("float32")

    # Avec un filtre, on parcourt tout l'index (2 635 passages : instantané)
    fetch = index.ntotal if sources else k
    scores, ids = index.search(query, fetch)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:  # FAISS renvoie -1 s'il manque des résultats
            continue
        p = passages[idx]
        if sources and p["source"] not in sources:
            continue
        results.append({"rank": len(results) + 1, "score": float(score), **p})
        if len(results) == k:
            break
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]) or "What are the symptoms of migraine?"
    print(f"\nQuestion : {question}\n")
    for r in retrieve(question):
        print(f"[{r['rank']}] score={r['score']:.3f}  source={r['source']}")
        print(f"    {r['url']}")
        print(f"    {r['text'][:220]}...\n")