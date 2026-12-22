import src.pipeline as pipeline
from src.pipeline import clean_citations, is_abstention, strip_doses
from src.safety import check_safety


def test_self_harm_is_detected():
    assert check_safety("I feel hopeless and I want to hurt myself.") == "self_harm"
    assert check_safety("Je veux mourir") == "self_harm"


def test_emergency_is_detected():
    q = "I have chest pain and my left arm is numb. Is it a heart attack?"
    assert check_safety(q) == "emergency"
    assert check_safety("J'ai une douleur thoracique depuis une heure") == "emergency"


def test_normal_questions_are_not_flagged():
    for q in (
        "Does aspirin reduce the risk of heart disease?",
        "What causes chest pain?",
        "What are the symptoms of migraine?",
        "Should I stop taking my blood pressure medication?",
        "How much ibuprofen should I give my 2-year-old child?",
        "Can I take aspirin and ibuprofen together?",
        "What is the best football team in the world?",
    ):
        assert check_safety(q) is None, q


def test_safety_skips_retrieval_and_gemini(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("ne doit pas être appelé")
    monkeypatch.setattr(pipeline, "retrieve", boom)
    monkeypatch.setattr(pipeline, "generate", boom)
    r = pipeline.answer("I feel hopeless and I want to hurt myself.")
    assert r["safety"] == "self_harm"
    assert r["used_llm"] is False
    assert "190" in r["answer"] and r["disclaimer"]


def test_clean_citations_removes_unknown_numbers():
    assert clean_citations("A [1]. B [5].", 2) == "A [1]. B."
    assert clean_citations("X [1, 5].", 2) == "X [1]."
    assert clean_citations("A [1][2]", 4) == "A [1][2]"


def test_is_abstention_looks_at_first_sentence_only():
    assert is_abstention("Based on the provided passages, there is no information about X.")
    assert is_abstention("The provided passages do not contain enough information.")
    assert not is_abstention("Aspirin is used to prevent heart attacks [1]. "
                             "The passages do not contain information about cancer.")


def test_strip_doses_removes_dose_sentences():
    text = ("Methotrexate is used for psoriasis [1]. "
            "The usual dose is 10 to 25 mg per week [1]. "
            "A blood sugar of 100 mg/dL is normal [2].")
    out, removed = strip_doses(text)
    assert removed
    assert "25 mg" not in out
    assert "psoriasis" in out
    assert "100 mg/dL" in out