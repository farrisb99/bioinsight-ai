"""Shared visual components and glossary."""
from html import escape
import streamlit as st

STYLES = """
<style>
.bio-hero { color:#f7fcff; background:linear-gradient(132deg,#102d3b,#14525a 75%,#1b6263);
  padding:clamp(1.35rem,4vw,3.2rem); border-radius:1.15rem; margin:.25rem 0 1.35rem; }
.bio-hero .bio-kicker { color:#ade5db; font-size:.77rem; font-weight:700; letter-spacing:.15em; text-transform:uppercase; }
.bio-hero h1 { margin:.5rem 0 .8rem; padding:0; color:#fff; line-height:1.12;
  font-size:clamp(1.9rem,4.1vw,3.35rem); letter-spacing:-.035em; max-width:39rem; }
.bio-hero p { color:#dceff1; padding:0; margin:.3rem 0 0; max-width:40rem; line-height:1.58; font-size:1.02rem; }
.bio-trail { margin:.1rem 0 .45rem; color:#40616a; letter-spacing:.1em; font-size:.74rem; font-weight:750; text-transform:uppercase; }
.bio-note { color:#0c4243; background:#e9f5f2; border-left:4px solid #238074;
  border-radius:0 .55rem .55rem 0; padding:.8rem 1rem; line-height:1.5; margin:.2rem 0 .65rem; }
.bio-note strong { color:#103f41; }
</style>
"""


def styles():
    st.html(STYLES)


def hero(*, preview=False):
    mode = "Portfolio preview" if preview else "Research workspace"
    st.html(f"""
    <section class="bio-hero" aria-label="About BioInsight AI">
      <div class="bio-kicker">BioInsight AI &nbsp; / &nbsp; {mode}</div>
      <h1>Test the model.<br>Check the evidence.</h1>
      <p>BioInsight AI helps you see whether a model works on a different group of samples,
      then check whether an AI explanation is actually supported by the evidence.</p>
    </section>
    """)


def trail(text):
    st.html(f'<div class="bio-trail">{escape(text)}</div>')


def note(label, text):
    st.html(f'<div class="bio-note"><strong>{escape(label)}</strong> {escape(text)}</div>')


def glossary():
    entries = [
        ("Biomarker", "A measurable biological feature studied for what it might tell us about a condition. A candidate is not automatically useful in practice."),
        ("Cohort", "A group of samples or people studied together. The internal holdout comes from the same source as training; an external cohort comes from a separate group."),
        ("ROC-AUC", "How well the model ranks positives above negatives across thresholds. 0.5 is chance-level ranking; 1.0 is perfect ranking. It is not the percent of people classified correctly."),
        ("Sensitivity and specificity", "At a chosen threshold, sensitivity is the fraction of positives correctly detected. Specificity is the fraction of negatives correctly ruled out."),
        ("Keyword and meaning-based search", "Keyword search looks for overlapping words. Meaning-based search looks for similar concepts using an embedding model. Neither guarantees a relevant or trustworthy source."),
        ("Citation and independent review", "A citation tells you which source was used. Check the text yourself: a real source can be irrelevant or can say something weaker than the draft."),
        ("Benchmark and replay", "A benchmark is a fixed set of test cases with an answer key. Replay feeds the key into the software to test scoring. A live run measures the model's answers on those cases."),
        ("Ollama, Qwen3 and Nomic", "Ollama runs models on your computer. Qwen3 writes or critiques text. Nomic converts text into numbers for meaning-based search."),
    ]
    for label, detail in entries:
        with st.expander(label):
            st.write(detail)


def restore_preference(key, default):
    """Restore a navigation setting after Streamlit unmounts its widget."""
    st.session_state.setdefault(key, st.session_state.get(f"preference_{key}", default))


def keep_preference(key):
    st.session_state[f"preference_{key}"] = st.session_state[key]
