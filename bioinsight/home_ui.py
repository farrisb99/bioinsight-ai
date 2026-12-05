"""Landing page, reusable guide and advanced tool directory."""
import streamlit as st

from bioinsight.interface import glossary, hero, note, trail


def home(navigate):
    hero()
    st.button("Start the guided example", type="primary", on_click=navigate, args=("Guided example",))
    st.caption("Start here if you’re new. The walkthrough uses simulated data and needs no model downloads or API keys.")
    st.subheader("What you can do")
    cards = [
        ("Ask about evidence", "Ask a question about sample sources or public research you’ve saved. Open the evidence behind an answer.", "Open evidence chat"),
        ("Test the AI", "See whether a model can get the citation right but still draw the wrong conclusion.", "Open the AI test"),
        ("Advanced tools", "Explore public studies, compare real research groups, and inspect the AI review workflows.", "Find research tools"),
    ]
    for col, (page, description, label) in zip(st.columns(3), cards):
        with col, st.container(border=True):
            st.markdown(f"#### {page}")
            st.write(description)
            st.button(label, width="stretch", on_click=navigate, args=(page,))
    note("What this is not:", "It is an independent research prototype for evidence review and model evaluation. It does not diagnose patients or replace a systematic review.")


def guide(navigate):
    trail("Help / Beginner guide")
    st.header("How to use BioInsight AI")
    st.write("You don’t have to use every page. Start with one question: do I want to understand a model, read evidence, or check what the AI got wrong?")
    with st.container(border=True):
        st.markdown("#### 1. Get the idea")
        st.write("Open the guided example. Compare a model on two simulated groups, then decide whether an explanation is supported. No installation beyond BioInsight is needed.")
        st.button("Open the walkthrough", on_click=navigate, args=("Guided example",))
    with st.container(border=True):
        st.markdown("#### 2. Read evidence")
        st.write("Open Ask about evidence and choose Sample sources. Try “Why did external cohort measurements shift?” To use published work, fetch public abstracts in Saved research, then choose Saved public abstracts in the chat.")
        st.button("Open Saved research", on_click=navigate, args=("Saved research",))
    with st.container(border=True):
        st.markdown("#### 3. Check what the AI got right")
        st.write("Open Test the AI. Start with answer-key replay to see how scoring works. Then run Qwen3 locally to get your model’s results and save a run to compare later.")
        st.button("Open the AI test", on_click=navigate, args=("Test the AI",))
    with st.expander("Set up optional local AI"):
        st.write("You don’t need Ollama for the walkthrough, keyword search, answer-key replay or inspecting evidence. Qwen3 is for drafting answers. Nomic is for meaning-based search.")
        st.code("ollama pull qwen3:4b\nollama pull nomic-embed-text:v1.5", language="bash")
        st.write("Run these in another terminal with Ollama running. After installing Nomic, go to Saved research and build the meaning-based index. If you already have the models, use `ollama list` to check instead of downloading again.")
    with st.expander("What is saved?"):
        st.write("Saved research and experiment results stay on this machine. The chat lives in the current browser session; export a result before closing if you want to keep it. Use only public or simulated data.")
    st.subheader("Plain-English glossary")
    glossary()


DIRECTORY = {
    "Find a public study": ["Cohort registry", "Scientific data explorer", "Literature explorer"],
    "Inspect or store a dataset": ["Expression data explorer", "Scientific database", "Scientific analytics studio"],
    "Train and compare models": ["Machine learning studio", "Cross-study transfer lab"],
    "Run AI research workflows": ["Scientific AI research assistant", "Scientific research workflow lab", "Scientific agent review lab"],
}
TOOL_NOTES = {
    "Cohort registry": "Review the candidate public studies and their sources.",
    "Scientific data explorer": "Look up a public GEO study by accession; this does not download its measurements.",
    "Literature explorer": "Search Europe PMC without adding records to the saved library.",
    "Expression data explorer": "Inspect a public GEO Series Matrix before saving it for analysis.",
    "Scientific database": "Review datasets, identifiers and provenance saved on this computer.",
    "Scientific analytics studio": "Explore patterns and group differences in a stored dataset.",
    "Machine learning studio": "Compare models on a stored cohort with cross-validation.",
    "Cross-study transfer lab": "Test a model trained on one public Parkinson’s dataset against another. Save both cohorts first.",
    "Scientific AI research assistant": "Retrieve and rank public papers before drafting a cited summary.",
    "Scientific research workflow lab": "Run a bounded research workflow and inspect its evidence trail.",
    "Scientific agent review lab": "Generate and critique claims about a completed cross-study model run. Run the transfer lab first.",
}


def choose_tool():
    trail("Advanced tools / Research workspace")
    st.header("Advanced research tools")
    st.write("Choose what you want to do first. These tools use public data or a previously completed run. The guided example does not require any of them.")
    group = st.selectbox("Research task", list(DIRECTORY), index=None, placeholder="Choose a task")
    if not group:
        note("Not sure where to begin?", "To use real study data, first find a public study, then inspect its dataset. To test the workflow without downloading data, use the guided example.")
        return None
    page = st.selectbox("Tool", DIRECTORY[group], key="advanced_tool_" + group)
    st.caption(TOOL_NOTES[page])
    st.divider()
    return page
