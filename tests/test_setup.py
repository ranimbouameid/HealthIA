import pytest
from google import genai

from src.config import GEMINI_API_KEY, GEMINI_MODEL


def test_api_key_present():
    assert GEMINI_API_KEY, "GEMINI_API_KEY est vide : vérifiez le fichier .env"


@pytest.mark.live
def test_gemini_connection():
    client = genai.Client(api_key=GEMINI_API_KEY)
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents="Réponds uniquement : OK",
    )
    assert "OK" in resp.text