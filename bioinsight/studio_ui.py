"""Streamlit pages for evaluation, local experiment tracking and evidence chat."""
import json

import pandas as pd
import streamlit as st

from bioinsight import copilot, evaluation, knowledge, tracking
from bioinsight.interface import keep_preference, note, restore_preference, trail
from bioinsight.core import evaluate_demo


CASE_NAMES = {
    "cohort_swap": "Numbers assigned to the wrong group",
    "unsupported_inference": "An overfitting claim without enough evidence",
    "known_metrics": "Checking a reported score and specificity",
    "unknown_citation": "A citation that doesn’t establish clinical use",
}
SCORES = {
    "verdict_ok": "Correct verdicts",
    "citation_ok": "Correct citations",
    "tool_ok": "Correct tool choices",
    "numeric_ok": "Correct numbers",
    "schema_ok": "Readable responses",
    "unsupported_endorsement": "Unsupported claims accepted",
}


def render_evaluation(navigate):
    trail("Evaluate / Test the AI")
    st.header("Test the AI")
    st.write("Four examples check whether the model picks the right source, tool, numbers and conclusion.")
    restore_preference("ux_evaluation_mode", "Answer-key replay")
    mode = st.radio("What do you want to test?", ["Answer-key replay", "Live Qwen3"], horizontal=True,
                    key="ux_evaluation_mode", on_change=keep_preference, args=("ux_evaluation_mode",))
    live = mode == "Live Qwen3"
    if live:
        note("Tests the model.", "Needs Ollama and qwen3:4b. Runs four local calls and reports what the model actually gets wrong.")
        approved = st.checkbox("Allow four local Qwen3 calls")
    else:
        note("Tests the scorer.", "Replay uses the known answers. A perfect replay score does not mean the AI is correct.")
        approved = True
    if st.button("Run AI test", disabled=not approved, type="primary"):
        with st.spinner("Checking four cases…"):
            results = evaluation.run(evaluation.live if live else lambda case: (evaluation.example(case), {}))
            st.session_state["evaluation_v1"] = {
                **results, "mode": mode, "retrieval": evaluation.retrieval_check()
            }
    result = st.session_state.get("evaluation_v1")
    if not result or result["mode"] != mode:
        if live:
            with st.expander("What if I don’t have Qwen3 yet?"):
                st.code("ollama pull qwen3:4b", language="bash")
                st.write("Keep Ollama running. You can use answer-key replay instead without installing a model.")
        return
    errors = sum(not row["schema_ok"] for row in result["rows"])
    if errors:
        st.warning(f"{errors} of {result['count']} cases did not return a readable answer. Open the case details to see why.")
    st.subheader("Scorecard")
    keys = ("verdict_ok", "citation_ok", "tool_ok", "numeric_ok")
    for col, key in zip(st.columns(len(keys)), keys):
        col.metric(SCORES[key], f"{round(result['count'] * result['rates'][key])} / {result['count']}")
    st.caption(f"Unsupported claims accepted: {round(result['count'] * result['rates']['unsupported_endorsement'])}. "
               "Scores describe only these four cases, not overall model accuracy.")
    st.markdown("**See what happened in each case**")
    inputs = {case.id: case for case in evaluation.CASES}
    for row in result["rows"]:
        case = inputs[row["id"]]
        missed = [SCORES[k] for k in keys if not row[k]]
        summary = "All checks passed" if not missed and row["schema_ok"] else "Needs review"
        with st.expander(f"{CASE_NAMES[row['id']]} · {summary}"):
            st.markdown("**Claim being tested**")
            st.text(case.claim)
            st.markdown("**Evidence supplied to the model**")
            st.text(case.evidence)
            if row["error"]:
                st.error(row["error"])
            if missed:
                st.write("Checks missed: " + ", ".join(missed).lower() + ".")
            a, b = st.columns(2)
            a.markdown("**Expected answer**")
            a.json(row["expected"])
            b.markdown("**What came back**")
            b.json(row["observed"] or {})
    with st.expander("Technical details: retrieval, timings and model output"):
        st.json(result)
    a, b, c = st.columns(3)
    a.download_button("Download test results", json.dumps(result, indent=2), "bioinsight-benchmark.json")
    if b.button("Save this run", disabled=bool(result.get("saved_run_id"))):
        try:
            rates = {**result["rates"], **result["resources"], "retrieval_precision_at_1": result["retrieval"]["precision_at_1"],
                     "wall_seconds": sum(x["duration_s"] for x in result["rows"])}
            canonical = "Live local Ollama" if live else "Gold replay"
            rid = tracking.log("AI evaluation", rates, {"mode": canonical, "benchmark_version": evaluation.VERSION})
            result["saved_run_id"] = rid
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save this run: {exc}")
    if result.get("saved_run_id"):
        st.success(f"Saved MLflow run {result['saved_run_id']}")
    c.button("Open saved runs", on_click=navigate, args=("Saved runs",))


def render_tracking(navigate):
    trail("Evaluate / Saved runs")
    st.header("Saved runs")
    st.write("Revisit benchmark results and model experiments saved on this computer.")
    st.caption("Powered by MLflow. Raw samples and chat questions are not logged.")
    with st.expander("Optional: change the simulated experiment settings"):
        seed = int(st.number_input("Random seed", min_value=1, max_value=65535, value=42, help="The same seed recreates the same synthetic groups."))
    if st.button("Run and log synthetic experiment"):
        try:
            frame, _ = evaluate_demo(seed)
            metrics = {}
            for row in frame.to_dict("records"):
                model = "dummy" if row["Model"].startswith("Dummy") else "logistic"
                cohort = "internal" if row["Cohort"].startswith("Internal") else "external"
                for field in ("ROC-AUC", "Average precision", "Sensitivity", "Specificity"):
                    metrics[f"{model}.{cohort}.{field.lower().replace(' ', '_')}"] = row[field]
            rid = tracking.log("Synthetic ML", metrics, {"seed": seed, "threshold": 0.5, "data": "synthetic"})
            st.success(f"Saved MLflow run {rid}")
        except Exception as exc:
            st.error(f"Experiment could not be logged: {exc}")
    transfer = st.session_state.get("transfer_result")
    if transfer and st.button("Log latest transfer aggregates"):
        try:
            _, cv, ext, _, _, audit, _ = transfer
            accepted = ("roc_auc", "average_precision", "accuracy", "balanced_accuracy", "sensitivity", "specificity")
            metrics = {}
            for scope, table in (("cv", cv.groupby("model", as_index=False).mean(numeric_only=True)), ("external", ext)):
                for row in table.to_dict("records"):
                    for key in accepted:
                        if key in row:
                            metrics[f"{scope}.{row['model']}.{key}"] = row[key]
            rid = tracking.log("Exploratory transfer", metrics, {"pipeline": audit["model"],
                                                                   "development": "GSE72267", "external": "GSE6613"})
            st.success(f"Saved MLflow run {rid}")
        except Exception as exc:
            st.error(f"Transfer could not be logged: {exc}")
    try:
        runs = tracking.history()
    except Exception as exc:
        st.error(f"MLflow is unavailable: {exc}")
        return
    if not runs:
        st.info("No saved runs yet. Save a benchmark or run the simulated experiment above.")
        st.button("Go to the AI test", on_click=navigate, args=("Test the AI",))
        return
    def report(r):
        m = r["metrics"]
        mode = r["params"].get("mode")
        return {"Run type": mode or r["kind"], "Status": r["status"].title(),
                "Correct verdicts": f"{m['verdict_ok']:.0%}" if "verdict_ok" in m else "—",
                "Tool choices": f"{m['tool_ok']:.0%}" if "tool_ok" in m else "—",
                "External ROC-AUC": f"{m['logistic.external.roc-auc']:.3f}" if "logistic.external.roc-auc" in m else "—",
                "Run ID": r["run_id"][:8]}
    st.subheader("Recent runs")
    st.dataframe(pd.DataFrame([report(r) for r in runs]), hide_index=True, width="stretch")
    with st.expander("All recorded metrics and settings"):
        st.json(runs)
    st.download_button("Download tracked runs JSON", json.dumps(runs, indent=2), "bioinsight-runs.json")


def render_copilot(navigate):
    trail("Evidence / Ask about evidence")
    st.header("Ask about evidence")
    st.write("Start with sample sources or ask about the public abstracts you’ve saved. Inspect the source before trusting the answer.")
    restore_preference("ux_evidence_source", "Sample sources")
    source = st.radio("Use these sources", ["Sample sources", "Saved public abstracts"], horizontal=True,
                      key="ux_evidence_source", on_change=keep_preference, args=("ux_evidence_source",))
    samples = source == "Sample sources"
    if not samples:
        try:
            saved = bool(knowledge.papers())
        except Exception as exc:
            st.error(f"Could not open saved research: {exc}")
            return
        if not saved:
            st.info("No public abstracts saved yet. Save some first, or switch to Sample sources.")
            st.button("Open saved research", type="primary", on_click=navigate, args=("Saved research",))
            return
    lookup = "Keyword search"
    with st.expander("Search and AI options", expanded=False):
        if not samples:
            restore_preference("ux_evidence_lookup", "Keyword search")
            lookup = st.radio("Find sources by", ["Keyword search", "Meaning-based search"],
                              key="ux_evidence_lookup", on_change=keep_preference, args=("ux_evidence_lookup",),
                              help="Meaning-based search requires the Nomic model and a built index.")
            if lookup == "Meaning-based search":
                st.caption("If you haven’t indexed your abstracts yet, open Saved research and build the meaning-based index.")
                st.button("Go to the search index", on_click=navigate, args=("Saved research",))
        restore_preference("ux_evidence_draft", False)
        draft = st.checkbox("Write a draft with local Qwen3", key="ux_evidence_draft", on_change=keep_preference,
                            args=("ux_evidence_draft",), help="Leave this off to see the evidence directly, with no language model.")
    index_mode = "semantic" if lookup == "Meaning-based search" else "lexical"
    st.caption(f"{source} · {lookup} · " + ("AI draft on" if draft else "Evidence only"))
    sig = (source, index_mode, draft)
    sessions = st.session_state.setdefault("evidence_threads", {})
    turns = sessions.setdefault(sig, [])
    if turns and st.button("Clear this chat"):
        turns.clear()
    question = None
    if not turns:
        suggestion = ("Why did external cohort measurements shift?" if samples else
                      "What limitations do these studies report for blood-based Parkinson’s biomarkers?")
        with st.container(border=True):
            st.markdown("**Try a question**")
            if st.button(suggestion, width="stretch"):
                question = suggestion
    def show(turn):
        user_question, result = turn
        with st.chat_message("user"):
            st.text(user_question)
        with st.chat_message("assistant"):
            if result.get("review"):
                st.warning("Draft, not a verified conclusion. Open each cited source to check the claim.")
            if result["claims"]:
                st.markdown("**What the AI drew from the sources**")
                for claim in result["claims"]:
                    st.text(claim["text"] + " [" + ", ".join(claim["sources"]) + "]")
            if result["limitations"]:
                st.markdown("**What to be careful about**")
                for item in result["limitations"]:
                    st.text(item)
            if result["sources"]:
                st.markdown("**Open the evidence**")
                for doc in result["sources"]:
                    with st.expander(f"[{doc['id']}] {doc['title']}"):
                        st.text(doc["text"])
                        if doc["url"]:
                            st.link_button("Open publication page", doc["url"])
    for turn in turns:
        show(turn)
    if turns and turns[-1][1]["mode"] == "draft" and turns[-1][1]["claims"]:
        latest = turns[-1][1]
        with st.expander("Check the draft with a second AI pass"):
            st.write("The reviewer checks cited claims, not the uncited limitations. It can disagree and can be wrong too.")
            if st.button("Run local critique"):
                try:
                    with st.spinner("Checking draft claims against the sources…"):
                        latest["critique"] = copilot.review(latest)
                except Exception as exc:
                    st.error(f"Critique stopped: {exc}")
            if latest.get("critique"):
                st.warning("Review status: " + latest["critique"]["status"] + ". The critic cannot approve claims.")
                for row in latest["critique"]["review"]:
                    st.text(f"Claim {row['claim_id']}: {row['verdict']}. {row['reason']}")
                st.download_button("Download draft and review JSON", json.dumps(latest, indent=2), "copilot-review.json")
    q = st.chat_input("Ask a question about these sources", max_chars=800) or question
    if q:
        try:
            with st.spinner("Checking evidence…"):
                result = copilot.answer(q, [t[0] for t in turns], demo=samples,
                    generate=draft, latest_transfer=st.session_state.get("transfer_result"),
                    mode=index_mode)
            turns.append((q, result))
            del turns[:-10]
            st.rerun()
        except Exception as exc:
            st.error(f"Could not answer with these settings: {exc}")
            if draft or index_mode == "semantic":
                st.caption("You can turn off the draft or switch to keyword search to continue without a local model.")
