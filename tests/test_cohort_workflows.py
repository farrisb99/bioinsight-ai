"""Regression checks exercise the actual load buttons with saved cohorts."""
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from bioinsight.storage import save_record

ROOT = Path(__file__).resolve().parents[1]


def seed_cohorts(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOINSIGHT_DATA_DIR", str(tmp_path / "data"))
    for offset, (accession, platform) in enumerate((("GSE72267", "GPL571"), ("GSE6613", "GPL96"))):
        ids = [f"GSM{offset * 100 + j}" for j in range(20)]
        meta = pd.DataFrame({"diagnosis": ["diagnosis: Healthy"] * 10 + ["diagnosis: Parkinson's disease"] * 10,
                             "platform_id": [platform] * 20}, index=ids)
        values = np.random.default_rng(12 + offset).normal(size=(120, 20))
        values[:4, 10:] += 1.0
        matrix = pd.DataFrame(values, index=[f"probe{i}" for i in range(120)], columns=ids)
        save_record({"samples": meta, "expression": matrix, "provenance": {
            "accession": accession, "filename": accession + "_series_matrix.txt.gz",
            "sha256_compressed_file": "synthetic-regression-" + accession,
        }})


def tool(group, tool_name):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
    app.sidebar.radio[0].set_value("Advanced tools").run()
    app.selectbox[0].set_value(group).run()
    app.selectbox[1].set_value(tool_name).run()
    return app


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.error and not app.exception, ([e.value for e in app.error], [e.message for e in app.exception])


def test_saved_cohort_loads_and_models(tmp_path, monkeypatch):
    seed_cohorts(tmp_path, monkeypatch)
    app = tool("Train and compare models", "Machine learning studio")
    click(app, "Load cohort for modelling")
    assert app.session_state["ml_loaded"][1][1].shape == (120, 20)
    app.checkbox[0].check()
    click(app, "Run exploratory cross-validation")
    assert any("Last completed run" in s.value for s in app.success)
    assert app.session_state["ml_result"][2].shape[0] == 10  # 2 models x 5 folds


def test_saved_cohorts_load_and_evaluate_transfer(tmp_path, monkeypatch):
    seed_cohorts(tmp_path, monkeypatch)
    app = tool("Train and compare models", "Cross-study transfer lab")
    click(app, "Load both cohorts")
    assert len(app.session_state["transfer_loaded"][1]) == 2
    app.checkbox[0].check()
    click(app, "Run fixed transfer evaluation")
    assert len(app.session_state["transfer_result"][2]) == 2


def test_saved_cohort_loads_and_runs_analytics(tmp_path, monkeypatch):
    seed_cohorts(tmp_path, monkeypatch)
    app = tool("Inspect or store a dataset", "Scientific analytics studio")
    click(app, "Load cohort for analysis")
    assert any("Loaded 20 samples" in s.value for s in app.success)
    app.checkbox[-1].check()
    click(app, "Run exploratory analysis")
    assert app.session_state["analytics_results"][2].shape == (20, 2)
