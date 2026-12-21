import sys
from collections import defaultdict
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, TOP_K
from src.embeddings import load_index, load_passages

PUBMED_PREFIX = "https://pubmed.ncbi.nlm.nih.gov/"


@lru_cache(maxsize=1)
def _resources():
    """Charge le modèle, l'index et les passages une seule fois."""
    return SentenceTransformer(EMBEDDING_MODEL), load_index(), load_passages()


@lru_cache(maxsize=1)
def _abstracts():
    """Pour chaque article PubMed : son texte complet (morceaux recollés)."""
    _, _, passages = _resources()
    parts = defaultdict(list)
    for p in passages:
        if p["url"].startswith(PUBMED_PREFIX):
            parts[p["url"]].append((p["chunk_index"], p["text"]))
    return {url: " ".join(t for _, t in sorted(chunks)) for url, chunks in parts.items()}


def _expand_abstracts(results):
    """Remplace chaque morceau PubMed par l'article entier, sans doublon."""
    texts = _abstracts()
    merged, seen = [], set()
    for p in results:
        url = p["url"]
        if url in texts:
            if url in seen:
                continue
            seen.add(url)
            p = {**p, "text": texts[url]}
        merged.append(p)
    return [{**p, "rank": i} for i, p in enumerate(merged, start=1)]


def retrieve(question, k=TOP_K, sources=None, whole_abstracts=False):
    """Renvoie les k passages les plus proches, du meilleur au moins bon.

    sources : liste de noms de jeux de données autorisés (None = tous).
    whole_abstracts : remplace les morceaux d'articles PubMed par l'article entier.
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
    return _expand_abstracts(results) if whole_abstracts else results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]) or "What are the symptoms of migraine?"
    print(f"\nQuestion : {question}\n")
    for r in retrieve(question):
        print(f"[{r['rank']}] score={r['score']:.3f}  source={r['source']}")
        print(f"    {r['url']}")
        print(f"    {r['text'][:220]}...\n")