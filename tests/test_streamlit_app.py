from pathlib import Path

from streamlit.testing.v1 import AppTest
from bioinsight.home_ui import DIRECTORY

ROOT = Path(__file__).resolve().parents[1]


def test_full_app_pages_start(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOINSIGHT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
    assert not app.exception
    for page in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and not app.error, page
    app.sidebar.radio[0].set_value("Advanced tools").run()
    for group, items in DIRECTORY.items():
        app.selectbox[0].set_value(group).run()
        for tool in items:
            app.selectbox[1].set_value(tool).run()
            assert not app.exception and not app.error, tool


def test_public_demo_validation_and_claim_review(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOINSIGHT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ROOT / "portfolio_demo.py"), default_timeout=25).run()
    assert not app.exception
    assert app.metric[0].label == "Internal holdout ROC-AUC"
    assert float(app.metric[1].value) < float(app.metric[0].value)
    app.button[0].click().run()
    assert not app.exception
    app.radio[1].set_value("Evidence is insufficient").run()
    assert not app.exception and "Worse performance" in app.success[0].value
    app.button[0].click().run()
    assert app.subheader[0].value == "What you just tested"
    assert not (tmp_path / "data").exists()
