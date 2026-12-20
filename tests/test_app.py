from streamlit.testing.v1 import AppTest

import src.pipeline as pipeline
from src.config import ROOT

APP_PATH = str(ROOT / "app.py")
EXAMPLE = "Does aspirin reduce the risk of heart disease?"


def _new_app():
    return AppTest.from_file(APP_PATH, default_timeout=120).run()


def test_app_loads_with_title_and_notice():
    at = _new_app()
    assert not at.exception
    assert at.title[0].value == "HealthIA"
    assert len(at.warning) >= 1


def test_off_topic_question_shows_no_info_message():
    at = _new_app()
    at.text_input(key="question").set_value("What is the best football team in the world?")
    at.button(key="ask").click().run()
    assert not at.exception
    assert any("pas trouvé" in i.value for i in at.info)


def test_cited_sources_are_displayed_as_chips(monkeypatch):
    monkeypatch.setattr(pipeline, "generate",
                        lambda q, p, retries=3: "Aspirin is used for X [1].")
    at = _new_app()
    at.text_input(key="question").set_value(EXAMPLE)
    at.button(key="ask").click().run()
    assert not at.exception
    assert any('class="chip"' in m.value for m in at.markdown)


def test_empty_question_gives_message_not_error():
    at = _new_app()
    at.button(key="ask").click().run()
    assert not at.exception
    assert any("question complète" in i.value for i in at.info)


def test_example_button_fills_the_question():
    at = _new_app()
    at.button(key="ex0").click().run()
    assert not at.exception
    assert at.text_input(key="question").value == EXAMPLE