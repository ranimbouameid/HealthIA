import src.eval_performance as perf


def test_summarize():
    s = perf.summarize([1, 2, 3, 4, 100])
    assert s["n"] == 5 and s["median"] == 3 and s["max"] == 100
    assert s["median"] <= s["p90"] <= s["p95"] <= s["max"]


def test_sample_questions_is_reproducible_and_unique():
    assert perf.sample_questions(5) == perf.sample_questions(5)
    assert len(set(perf.sample_questions(20))) == 20