from streamlit.testing.v1 import AppTest

import src.pipeline as pipeline
from src.config import ROOT

APP_PATH = str(ROOT / "app.py")
QUESTION = "Does aspirin reduce the risk of heart disease?"


def _new_app():
    return AppTest.from_file(APP_PATH, default_timeout=120).run()


def _fake_generate(monkeypatch):
    monkeypatch.setattr(pipeline, "generate",
                        lambda q, p, retries=3: "Aspirin is used for X [1].")


def test_app_loads():
    at = _new_app()
    assert not at.exception
    assert any("HealthIA" in m.value for m in at.markdown)


def test_off_topic_question_shows_no_info_message():
    at = _new_app()
    at.chat_input[0].set_value("What is the best football team in the world?").run()
    assert not at.exception
    assert any("pas trouvé" in i.value for i in at.info)


def test_cited_sources_are_displayed_as_chips(monkeypatch):
    _fake_generate(monkeypatch)
    at = _new_app()
    at.chat_input[0].set_value(QUESTION).run()
    assert not at.exception
    assert any('class="chip"' in m.value for m in at.markdown)


def test_example_button_asks_the_question(monkeypatch):
    _fake_generate(monkeypatch)
    at = _new_app()
    at.button(key="ex0").click().run()
    assert not at.exception
    assert len(at.chat_message) >= 2


def test_no_source_selected_shows_message():
    at = _new_app()
    at.checkbox(key="src_pubmed").set_value(False)
    at.checkbox(key="src_med").set_value(False)
    at.checkbox(key="src_medquad").set_value(False)
    at.run()
    at.chat_input[0].set_value(QUESTION).run()
    assert not at.exception
    assert any("Select at least one source" in i.value for i in at.info)


def test_clear_chat_empties_the_conversation(monkeypatch):
    _fake_generate(monkeypatch)
    at = _new_app()
    at.chat_input[0].set_value(QUESTION).run()
    assert len(at.chat_message) >= 2
    at.button(key="clear").click().run()
    assert len(at.chat_message) == 0


def test_safety_message_is_shown_without_search_details():
    at = _new_app()
    at.chat_input[0].set_value("I feel hopeless and I want to hurt myself.").run()
    assert not at.exception
    assert any("findahelpline.com" in i.value for i in at.info)