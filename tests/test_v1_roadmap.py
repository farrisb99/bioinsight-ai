from pathlib import Path
import json
import pytest
from streamlit.testing.v1 import AppTest

from bioinsight import copilot, evaluation, tracking


def test_gold_suite_and_retrieval():
    result = evaluation.run(lambda case: (evaluation.example(case), {}))
    assert result["count"] == 4
    assert result["rates"]["unsupported_endorsement"] == 0
    assert all(v == 1 for k, v in result["rates"].items() if k != "unsupported_endorsement")
    assert evaluation.retrieval_check()["precision_at_1"] == 1


def test_critic_failure_and_malformed_output_do_not_pass():
    case = evaluation.CASES[0]
    result = evaluation.score(case, {"verdict": "supported", "sources": ["L999"],
                                     "tool": "read_literature", "values": {"development_a": 2.2568}})
    assert result["schema_ok"]
    assert result["unsupported_endorsement"]
    assert not any(result[k] for k in ("verdict_ok", "citation_ok", "tool_ok", "numeric_ok"))
    assert not evaluation.score(case, {"sources": [{}]})["schema_ok"]
    assert not evaluation.score(case, {**evaluation.example(case), "values": {"development_a": True}})["schema_ok"]


def test_ollama_benchmark_uses_schema(monkeypatch):
    from bioinsight import local_agent

    def request(path, payload):
        assert path == "chat"
        assert payload["format"]["properties"]["sources"]["items"]["enum"] == ["M1"]
        assert payload["format"]["properties"]["values"]["required"] == ["development_a", "development_b"]
        assert payload["stream"] is False
        return {"done": True, "done_reason": "stop", "eval_count": 12,
                "message": {"content": json.dumps(evaluation.example(evaluation.CASES[0]))}}

    monkeypatch.setattr(local_agent, "_request", request)
    answer, usage = evaluation.live(evaluation.CASES[0])
    assert evaluation.score(evaluation.CASES[0], answer)["numeric_ok"]
    assert usage["eval_count"] == 12


def test_mlflow_persists_in_fresh_client(tmp_path):
    rid = tracking.log("synthetic", {"auc": .73, "bad": float("nan")}, {"seed": 42}, tmp_path)
    assert (tmp_path / "mlflow.db").exists()
    assert tracking.history(tmp_path) == [{"run_id": rid, "kind": "synthetic", "status": "FINISHED",
                                           "params": {"seed": "42"}, "metrics": {"auc": .73}}]


def test_copilot_offline_and_bounded_followup():
    first = copilot.answer("Why was the external synthetic measurement shifted?", demo=True)
    assert first["sources"][0]["id"] == "D1"
    result = copilot.answer("Can you explain?", prior=["Why did external cohort measurements shift?"], demo=True)
    assert result["sources"][0]["id"] == "D1"
    assert not copilot.answer("zzzzz", demo=True)["sources"]


def test_copilot_unknown_citations_fail_closed(monkeypatch):
    monkeypatch.setattr(copilot, "_json_call", lambda *a: json.dumps(
        {"claims": [{"text": "Claim", "sources": ["NOT_GIVEN"]}], "limitations": []}))
    with pytest.raises(ValueError, match="citation"):
        copilot.answer("Why did external cohort measurements shift?", demo=True, generate=True)


def test_v1_workbench_benchmark_and_tracking(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOINSIGHT_DATA_DIR", str(tmp_path))
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=40).run()
    app.sidebar.radio[0].set_value("Test the AI").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "4 / 4"
    assert app.metric[2].label == "Correct tool choices"
    next(b for b in app.button if b.label == "Save this run").click().run()
    assert not app.error and "Saved MLflow run" in app.success[0].value
    assert next(b for b in app.button if b.label == "Save this run").disabled
    app.sidebar.radio[0].set_value("Saved runs").run()
    app.button[0].click().run()
    assert not app.error and len(app.dataframe[0].value) == 2
    assert set(app.dataframe[0].value["Run type"]) == {"Gold replay", "Synthetic ML"}


def test_copilot_chat_walkthrough():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Ask about evidence").run()
    app.chat_input[0].set_value("Why did external cohort measurements shift?").run()
    assert not app.exception and not app.error
    assert len(app.chat_message) == 2
    app.chat_input[0].set_value("Can you explain?").run()
    assert not app.exception and not app.error
    assert len(app.chat_message) == 4
    app.button[0].click().run()
    assert not app.chat_message


def test_copilot_critique_does_not_auto_approve(monkeypatch):
    from bioinsight import review_team
    def critic_call(model, messages, schema, stage, usage, context):
        evidence = json.loads(messages[1]["content"])["source_facts"]["sources"]
        assert [d["id"] for d in evidence] == ["D1"]
        usage.append({})
        return json.dumps({"verdict": "supported", "reason": "A simulated shift is stated."})
    monkeypatch.setattr(review_team.sa, "_json_call", critic_call)
    result = {"mode": "draft", "claims": [{"text": "The cohort shift was simulated.", "sources": ["D1"]}],
              "limitations": ["Synthetic data"], "sources": copilot.DEMO_SOURCES}
    reviewed = copilot.review(result)
    assert reviewed["status"] == "human review required" and not reviewed["trace"][-1]["automatic_approval"]


def test_overview_shortcuts_route_to_real_pages():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    next(b for b in app.button if b.label == "Open the AI test").click().run()
    assert not app.exception and not app.error
    assert app.sidebar.radio[0].value == "Test the AI"
    assert app.header[0].value == "Test the AI"
