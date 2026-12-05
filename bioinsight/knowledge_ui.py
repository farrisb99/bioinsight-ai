"""Offline knowledge base: explicit public retrieval, local indexing, human-reviewed synthesis."""
import json
import streamlit as st
from bioinsight import knowledge as kb, rag, structured_agent, workflow
from bioinsight.interface import note, trail


def render(navigate):
    trail("Evidence / Saved research")
    st.header("Saved research")
    st.write("Bring public paper abstracts into your local library. Search them here or ask about them in the evidence chat.")
    st.subheader("1. Add abstracts")
    st.caption("The starter query searches Europe PMC for research on Parkinson’s, blood and biomarkers. Fetching requires internet; searching saved records does not.")
    q = st.text_input("Public research query", workflow.DEFAULT_QUERY, max_chars=500)
    if st.button("Fetch and save public abstracts", type="primary"):
        try:
            with st.spinner("Retrieving public abstracts…"):
                docs = rag.retrieve(q)
                n = kb.save_documents(docs, q)
            st.success(f"{len(docs)} abstracts retrieved; {n} new or changed records saved.")
        except Exception as exc:
            st.error(f"Could not fetch abstracts: {exc}. Previously saved abstracts are still available.")
    try:
        docs = kb.papers()
    except Exception as exc:
        st.error(f"Could not open your saved research: {exc}")
        return
    st.metric("Abstracts saved", len(docs))
    if not docs:
        note("Nothing is saved yet.", "Use Fetch and save public abstracts, or try the sample sources in evidence chat without going online.")
        st.button("Open evidence chat", on_click=navigate, args=("Ask about evidence",))
        return
    with st.expander("Browse saved sources and their provenance"):
        st.dataframe([{k: d[k] for k in ("title", "year", "retrieved_utc", "url", "sha256")} for d in docs], width="stretch")
    st.subheader("2. Search or ask a question")
    st.button("Ask about saved research", on_click=navigate, args=("Ask about evidence", True))
    st.caption("Keyword search works immediately. Meaning-based search is optional and needs a local index.")
    mode = st.radio("Search method", ["Keyword search", "Meaning-based search"], horizontal=True)
    semantic = mode == "Meaning-based search"
    if semantic:
        with st.expander("Set up or rebuild the meaning-based index", expanded=True):
            st.write("Nomic matches the meaning of your question to saved excerpts. Install it in another terminal while BioInsight is running.")
            st.code("ollama pull " + kb.MODEL, language="bash")
            if st.button("Build or refresh vector index"):
                try:
                    with st.spinner("Indexing saved abstracts locally…"):
                        n = kb.index()
                    st.success(f"{n} abstracts newly indexed or refreshed.")
                except Exception as exc:
                    st.error(f"Could not build the index: {exc}")
                    st.caption("Switch to keyword search to continue without the index.")
    question = st.text_area("What are you looking for?", "Why might blood transcriptomic classifiers for Parkinson’s disease fail to generalise across cohorts?", max_chars=1500)
    with st.expander("Optional: require a topic or phrase"):
        topic = st.text_input("Required topic phrases", "Parkinson, Parkinsons", max_chars=150)
    sig=(question,topic,mode,tuple((d['url'],d['sha256']) for d in docs))
    if st.button('Search saved abstracts',disabled=not docs):
        st.session_state.pop('kb_result',None)
        try:
            with st.spinner('Ranking saved evidence…'):
                matches=kb.search(question,topic,'semantic' if semantic else 'lexical')
            st.session_state.kb_result={'signature':sig,'matches':matches}
        except Exception as e: st.error(str(e))
    record=st.session_state.get('kb_result')
    if not record or record['signature']!=sig:return
    matches=record['matches']
    if not matches: st.info('No matching saved abstracts.');return
    st.caption('Scores are relative retrieval signals, not validated relevance probabilities. Review titles and abstracts before use.')
    for d in matches:
        with st.expander(f"[{d['id']}] {d['title']} — {d['score']:.3f}"):
            st.link_button('Open source',d['url']); st.caption('Saved '+d['retrieved_utc']+' | '+('Abstract truncated during retrieval' if d['truncated'] else 'Retrieved abstract'))
            if 'matched_excerpt' in d: st.markdown('**Best-matching excerpt**');st.text(d['matched_excerpt'])
            st.markdown('**Saved abstract**');st.text(d['text'])
    st.download_button('Export ranked evidence JSON',json.dumps(matches,indent=2,ensure_ascii=False),'saved_evidence.json','application/json')
    st.divider()
    st.subheader('Advanced: let the local AI plan an investigation')
    st.caption('Optional. Choose three to five abstracts yourself before letting the agent select evidence tools.')
    options={d['id']:d for d in matches}
    selected=st.multiselect('Select relevant abstracts after review',list(options),default=[],format_func=lambda x: x+' — '+options[x]['title'])
    local=rag.model_evidence(st.session_state.get('transfer_result'))
    include=st.checkbox('Include latest local model metrics (M1)',disabled=not local,value=bool(local))
    approved=st.checkbox('I reviewed the selected abstracts and approve local inference.')
    a_sig=(sig,tuple(selected),local['text'] if include and local else None)
    if st.button('Run offline evidence agent',disabled=not (approved and 3<=len(selected)<=5)):
        st.session_state.pop('kb_agent',None)
        try:
            packet={'status':'review_required','evidence':[options[x] for x in selected],'local':local if include else None,'report':{'limitations':['Saved public abstracts only; not a systematic review. Verify each claim. No clinical use.']}}
            with st.spinner('Running local scientific tools…'): result=structured_agent.run(question,packet,'qwen3:4b')
            st.session_state.kb_agent={'signature':a_sig,'result':result}
        except Exception as e: st.error(f'Agent stopped: {e}')
    a=st.session_state.get('kb_agent')
    if a and a['signature']==a_sig:
        from bioinsight.workflow_ui import _show_agent
        _show_agent(a['result'])
        st.download_button('Export offline agent audit',json.dumps(a['result'],indent=2,ensure_ascii=False),'offline_agent.json','application/json')
