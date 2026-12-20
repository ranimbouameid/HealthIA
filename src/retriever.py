import sys
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, TOP_K
from src.embeddings import load_index, load_passages


@lru_cache(maxsize=1)
def _resources():
    """Charge le modèle, l'index et les passages une seule fois."""
    return SentenceTransformer(EMBEDDING_MODEL), load_index(), load_passages()


def retrieve(question, k=TOP_K):
    """Renvoie les k passages les plus proches de la question, du meilleur au moins bon."""
    model, index, passages = _resources()
    query = model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(query, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), start=1):
        if idx == -1:  # FAISS renvoie -1 s'il manque des résultats
            continue
        results.append({"rank": rank, "score": float(score), **passages[idx]})
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]) or "What are the symptoms of migraine?"
    print(f"\nQuestion : {question}\n")
    for r in retrieve(question):
        print(f"[{r['rank']}] score={r['score']:.3f}  source={r['source']}")
        print(f"    {r['url']}")
        print(f"    {r['text'][:220]}...\n")