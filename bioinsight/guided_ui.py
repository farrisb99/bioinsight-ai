"""A guided workflow with no downloads, accounts or live AI."""
import pandas as pd
import plotly.express as px
import streamlit as st

from bioinsight.core import evaluate_demo
from bioinsight.interface import keep_preference, note, restore_preference, trail

STEPS = ["1. Compare two groups", "2. Check a claim", "3. Choose what to do next"]


def validation():
    metrics, curves = evaluate_demo()
    model = metrics[metrics["Model"] == "Logistic regression"]
    before, after = (float(n) for n in model["ROC-AUC"])
    a, b = st.columns(2)
    a.metric("Internal holdout ROC-AUC", f"{before:.3f}", help="New samples from the same simulated source as the training samples.")
    b.metric("External cohort ROC-AUC", f"{after:.3f}", delta=f"{after-before:+.3f} vs internal", help="Samples from a different simulated group.")
    st.caption("ROC-AUC measures ranking, not accuracy. 0.50 is chance-level ranking; 1.00 is perfect ranking.")
    note("What changed?", "The model stayed the same. The external group had shifted measurements and weaker separation, so ranking became harder.")
    with st.expander("See the ROC chart and all model scores"):
        roc = pd.concat([frame.assign(Model=name, Cohort=cohort) for (name, cohort), frame in curves.items()], ignore_index=True)
        fig = px.line(
            roc, x="False positive rate", y="True positive rate", color="Cohort",
            line_dash="Model", color_discrete_sequence=["#16847a", "#ad681f"],
            labels={"Cohort": "Sample group"}, title="How the models rank simulated samples",
        )
        fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0), margin=dict(l=10, r=12, t=50, b=95), height=460)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(metrics.round(3), hide_index=True, width="stretch")
        st.caption("ROC-AUC measures ranking. Sensitivity and specificity here use one fixed threshold (0.5). A dummy baseline is a simple comparison model.")
    st.download_button("Download example scores (CSV)", metrics.to_csv(index=False), "synthetic_metrics.csv", "text/csv")


def claim_check():
    st.write("A source, a draft answer and a reviewer can disagree. Decide what the evidence actually supports.")
    with st.container(border=True):
        st.markdown("**Source**")
        st.write("The example used simulated samples. The external group was deliberately made different. No patient data were used.")
        st.markdown("**AI draft**")
        st.write("Because the model performed worse externally, this proves it overfit and can never work on patient data.")
    choices = ["Supported by the source", "Evidence is insufficient", "The source proves the opposite"]
    answer = st.radio("How would you judge that draft?", choices, index=None, key="guided_claim_answer")
    if answer:
        if answer == choices[1]:
            st.success("Right. Worse performance is an observation, not proof of the cause or of future clinical performance.")
        else:
            st.info("There isn’t enough evidence. The experiment shows a performance drop under an intentional shift, not why every possible real cohort would behave that way.")
        with st.expander("Could the AI reviewer make a mistake too?"):
            st.write("Yes. It could reject the overfitting claim for the wrong reason. Review the explanation as well as the verdict.")
    st.caption("This exercise uses a fixed teaching example; no AI model is called.")


def render(*, preview=False, navigate=None):
    trail("Start here / Guided example")
    st.header("Your first BioInsight walkthrough")
    st.caption("A short, simulated walkthrough. No patient data, model downloads or API keys.")
    restore_preference("guided_step", STEPS[0])
    step = st.radio("Walkthrough step", STEPS, horizontal=True, key="guided_step", label_visibility="collapsed",
                    on_change=keep_preference, args=("guided_step",))
    step_index = STEPS.index(step)
    st.progress((step_index + 1) / len(STEPS), text=f"Step {step_index + 1} of {len(STEPS)}")
    if step_index == 0:
        st.subheader("Does the model hold up on a different group?")
        st.write("A model is trained on one group, then tested on a group from the same source and on a deliberately different group. Here, all three groups are simulated.")
        validation()
    elif step_index == 1:
        st.subheader("Can you trust the explanation?")
        claim_check()
    else:
        st.subheader("What you just tested")
        st.write("You compared model performance across two groups and checked whether an AI claim followed from its source. They’re different checks; passing one doesn’t imply passing the other.")
        if preview:
            note("Want to go further?", "The full local workspace lets you search public research, compare study cohorts, test a local AI model and save results.")
        else:
            note("Try your own question.", "Start with sample sources, or add public research to build a source library.")
            st.button("Ask about evidence", type="primary", on_click=navigate, args=("Ask about evidence",))
    if step_index < len(STEPS) - 1:
        st.button("Next step", type="primary", on_click=_go, args=(step_index + 1,))
    if step_index > 0:
        st.button("Previous step", on_click=_go, args=(step_index - 1,))


def _go(step):
    st.session_state["guided_step"] = STEPS[step]
    keep_preference("guided_step")
