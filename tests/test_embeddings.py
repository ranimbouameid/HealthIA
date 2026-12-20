import json

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL
from src.embeddings import (
    META_PATH, load_index, load_passages, text_for_embedding,
)


def test_index_matches_passages():
    index = load_index()
    assert index.ntotal == len(load_passages())
    with open(META_PATH, encoding="utf-8") as f:
        assert json.load(f)["dimension"] == index.d == 384


def test_each_passage_finds_itself():
    """Un passage utilisé comme requête doit revenir en premier."""
    index = load_index()
    passages = load_passages()
    model = SentenceTransformer(EMBEDDING_MODEL)
    for i in (0, 500, 1500, len(passages) - 1):
        query = model.encode(
            [text_for_embedding(passages[i])],
            normalize_embeddings=True,
        ).astype("float32")
        _, ids = index.search(query, 1)
        assert ids[0][0] == i


def test_related_text_is_closer_than_unrelated():
    model = SentenceTransformer(EMBEDDING_MODEL)
    q, a, b = model.encode(
        [
            "How is high blood pressure treated?",
            "Hypertension is managed with lifestyle changes and antihypertensive drugs.",
            "The recipe needs two cups of flour and three eggs.",
        ],
        normalize_embeddings=True,
    )
    assert float(q @ a) > float(q @ b)