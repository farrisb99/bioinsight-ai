from pathlib import Path

from streamlit.testing.v1 import AppTest

from bioinsight import knowledge, rag

ROOT = Path(__file__).resolve().parents[1]


def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()


def button(session, label):
    return next(b for b in session.button if b.label == label)


def test_guided_start_to_evidence():
    session = app()
    button(session, "Start the guided example").click().run()
    assert session.sidebar.radio[0].value == "Guided example"
    button(session, "Next step").click().run()
    next(w for w in session.radio if w.label == "How would you judge that draft?").set_value("Supported by the source").run()
    assert "There isn’t enough evidence" in session.info[0].value
    next(w for w in session.radio if w.label == "How would you judge that draft?").set_value("Evidence is insufficient").run()
    assert session.success[0].value.startswith("Right.")
    button(session, "Next step").click().run()
    button(session, "Ask about evidence").click().run()
    button(session, "Why did external cohort measurements shift?").click().run()
    assert session.sidebar.radio[0].value == "Ask about evidence"
    assert not session.error and len(session.chat_message) == 2


def test_saved_research_empty_and_real_workflow(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOINSIGHT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(rag, "retrieve", lambda query: [{
        "url": "https://europepmc.org/article/fixture/research",
        "title": "Parkinson’s blood biomarker limitations",
        "text": "Synthetic test source: longitudinal validation is pending.",
    }])
    session = app()
    session.sidebar.radio[0].set_value("Ask about evidence").run()
    next(w for w in session.radio if w.label == "Use these sources").set_value("Saved public abstracts").run()
    assert "No public abstracts saved" in session.info[0].value
    button(session, "Open saved research").click().run()
    button(session, "Fetch and save public abstracts").click().run()
    assert session.metric[0].value == "1"
    assert len(knowledge.papers()) == 1
    button(session, "Ask about saved research").click().run()
    assert next(w for w in session.radio if w.label == "Use these sources").value == "Saved public abstracts"
    button(session, "What limitations do these studies report for blood-based Parkinson’s biomarkers?").click().run()
    assert len(session.chat_message) == 2 and not session.error


def test_live_model_requires_opt_in():
    session = app()
    session.sidebar.radio[0].set_value("Test the AI").run()
    next(w for w in session.radio if w.label == "What do you want to test?").set_value("Live Qwen3").run()
    assert button(session, "Run AI test").disabled
    assert "What if I don’t have Qwen3 yet?" in [e.label for e in session.expander]
    session.checkbox[0].check().run()
    assert not button(session, "Run AI test").disabled


def test_settings_and_walkthrough_state_survive_navigation():
    session = app()
    button(session, "Start the guided example").click().run()
    button(session, "Next step").click().run()
    session.sidebar.radio[0].set_value("Test the AI").run()
    next(w for w in session.radio if w.label == "What do you want to test?").set_value("Live Qwen3").run()
    session.sidebar.radio[0].set_value("Guided example").run()
    assert session.subheader[0].value == "Can you trust the explanation?"
    session.sidebar.radio[0].set_value("Test the AI").run()
    assert next(w for w in session.radio if w.label == "What do you want to test?").value == "Live Qwen3"
    assert button(session, "Run AI test").disabled  # consent is not persisted
