"""Local model-only agent team; separate author and critic, no automatic approval."""
import json
from importlib.util import find_spec
import streamlit as st
from bioinsight import review_team, rag, local_agent


def render():
    st.header('Scientific agent review lab')
    st.caption('Local author → scientific critic → deterministic human-review gate. No Europe PMC or OpenAI calls.')
    st.warning('Draft and critic are AI outputs, not verified scientific conclusions. Compare each claim with the source tables. No clinical use.')
    local=rag.model_evidence(st.session_state.get('transfer_result'))
    if not local:
        st.info('Run Cross-study transfer lab in this browser session first.'); return
    facts=review_team.source_facts(local)
    st.subheader('Source values (from the stored evaluation result)')
    st.caption(f"Development: {facts['development_cohort']} | External: {facts['external_cohort']} | Run: {facts['run_utc']}")
    st.dataframe([{'metric':k,'internal CV':facts['internal_cross_validation'].get(k),'external':facts['external_evaluation'].get(k)} for k in review_team.METRICS],width='stretch')
    st.json(facts['external_confusion_counts'])
    st.dataframe(facts['attributions'],width='stretch')
    engine=st.radio('Review engine',['LangGraph','Python fallback'] if find_spec('langgraph') else ['Python fallback'])
    model=st.selectbox('Local reviewer and author model',local_agent.MODELS)
    question=st.text_area('Review question',review_team.QUESTION,max_chars=1500)
    approve=st.checkbox('I approve local inference over these aggregate results.',key='team_approve')
    signature=(local['text'],engine,model,question)
    if st.button('Run local scientific agent team',disabled=not approve or not question.strip()):
        st.session_state.pop('team_record',None)
        try:
            with st.spinner('Author planning, drafting and reviewing each claim separately…'):
                r=review_team.run(local,model,'langgraph' if engine=='LangGraph' else 'python',question)
            st.session_state.team_record={'signature':signature,'result':r}
        except Exception as e: st.error(f'Agent team stopped: {e}')
    saved=st.session_state.get('team_record')
    if not saved or saved['signature']!=signature: return
    r=saved['result']; st.subheader('Execution trace');st.dataframe(r['trace'],width='stretch')
    if r['status']=='flagged for correction': st.error('One or more draft claims flagged. Do not treat this draft as verified.')
    elif r['status']=='review incomplete': st.error('One or more claims could not be reviewed. Draft is unverified; compare it with the source values.')
    else: st.warning(r['status']+' — no automatic approval.')
    st.subheader('Claim-by-claim review')
    st.caption('Python assigns claim IDs. A review unavailable label means no valid critic verdict was returned; it is not a scientific verdict.')
    reviews={x['claim_id']:x for x in r['review']}
    for i,c in enumerate(r['draft']['answer']['claims'],1):
        st.text(f"Claim {i}: {c['text']} "+' '.join('['+s+']' for s in c['sources']))
        v=reviews[i];st.write(f"Critic: {v['verdict']} — {v['reason']}")
    st.subheader('Limitations')
    for item in r['limitations']+r['draft']['answer']['limitations']: st.text(item)
    with st.expander('Local inference telemetry'):
        st.json(r['draft']['usage']+r['review_usage'])
    st.download_button('Export agent review audit (JSON)',json.dumps(r,indent=2,allow_nan=False),'agent_review.json','application/json')
