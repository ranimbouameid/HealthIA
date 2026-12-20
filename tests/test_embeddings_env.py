from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL


def test_embedding_model_loads():
    model = SentenceTransformer(EMBEDDING_MODEL)
    vec = model.encode("What is diabetes?")
    assert vec.shape == (384,)