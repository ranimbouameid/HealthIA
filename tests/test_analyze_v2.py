from src.analyze_v2 import context_differs

P = "https://pubmed.ncbi.nlm.nih.gov/1/"


def test_context_differs():
    by_id = {"a": {"url": P}, "b": {"url": P}, "c": {"url": "https://medlineplus.gov/x"}}
    chunks = {P: 2, "https://medlineplus.gov/x": 1}
    assert context_differs(["a"], by_id, chunks) is True
    assert context_differs(["a", "b"], by_id, chunks) is False
    assert context_differs(["c"], by_id, chunks) is False