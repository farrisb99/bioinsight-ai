"""Scientific evidence workspace with explicit approval before paid API calls."""
import os,json
from datetime import datetime,timezone
import streamlit as st
from bioinsight.rag import retrieve,rank,generate,model_evidence,filter_topic

def render():
    st.header('Scientific AI research assistant')
    st.caption('Europe PMC abstract retrieval → vector ranking → optional LLM synthesis → citation ID checks. Research use only.')
    st.info('Free evidence mode works without an API key. Optional OpenAI embeddings and generation send the question, public abstracts and (if selected) aggregate model metrics to OpenAI and may incur charges. No raw sample data are sent.')
    question=st.text_area('Research question','Why might blood transcriptomic classifiers for Parkinson’s disease fail to generalise across independent cohorts?',max_chars=1500)
    query=st.text_input('Europe PMC search query','TITLE_ABS:Parkinson AND TITLE_ABS:blood AND (TITLE_ABS:transcriptomics OR TITLE_ABS:"gene expression")',max_chars=500)
    topic=st.text_input('Required topic phrase (comma-separated alternatives)', 'Parkinson, Parkinsons',max_chars=150)
    st.caption('At least one phrase must occur in the title or abstract. Change this for other diseases; lexical matching can miss relevant synonyms.')
    mode=st.radio('Retrieval method',['Free local TF-IDF','OpenAI semantic embeddings'])
    local=model_evidence(st.session_state.get('transfer_result'))
    if not local: st.caption('To include actual model evidence, rerun the Cross-study transfer lab in this session and return here.')
    include=st.checkbox('Include aggregate evidence from the latest local transfer run',value=bool(local),disabled=not bool(local))
    key=os.environ.get('OPENAI_API_KEY')
    st.caption('OpenAI API key detected in environment.' if key else 'No OpenAI API key detected; free evidence mode remains available.')
    consent=st.checkbox('I approve sending public literature, my question and selected aggregate results to OpenAI for paid API requests.')
    signature=(question,query,topic,mode,local['text'] if local and include else None)
    if st.button('Retrieve and rank evidence'):
        st.session_state.pop('rag_record',None)
        try:
            if mode.startswith('OpenAI') and (not consent or not key): raise ValueError('API key and approval required for semantic retrieval.')
            with st.spinner('Retrieving and ranking public abstracts…'):
                docs=retrieve(query)
                eligible=filter_topic(docs,topic)
                chosen=rank(question,eligible,'semantic' if mode.startswith('OpenAI') else 'local',key)
            evidence=chosen+([local] if include and local else [])
            st.session_state.rag_record={'signature':signature,'question':question,'query':query,'method':mode,'retrieved_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':len(docs),'topic_matches':len(eligible),'topic':topic,'evidence':evidence}
        except Exception as e: st.error(f'Retrieval failed: {e}')
    record=st.session_state.get('rag_record')
    if not record or record['signature']!=signature: return
    evidence=record['evidence']
    st.write(f"Ranked {record['candidate_count']} candidate abstracts; {record['topic_matches']} matched the required topic; selected {sum(d['id'].startswith('P') for d in evidence)}.")
    if not any(d['id'].startswith('P') for d in evidence): st.warning('No matching literature. Refine the search; generation is disabled.'); return
    st.subheader('Evidence cards')
    for d in evidence:
        with st.expander(f"[{d['id']}] {d['title']}"):
            if d['url']: st.link_button('Open source',d['url']); st.caption(f"Year {d['year']} | cosine similarity {d['score']:.3f} | abstract only")
            else: st.caption('Local aggregate result; not peer reviewed.')
            st.text(d['text'])
            if d.get('truncated'): st.caption('Abstract truncated to 6,000 characters.')
    st.subheader('Optional AI synthesis')
    model=st.text_input('OpenAI model','gpt-4.1-mini',max_chars=80)
    if st.button('Generate cited research answer',disabled=not bool(key and consent)):
        record.pop('generation',None)
        try:
            with st.spinner('Generating and checking citation IDs…'):
                record['generation']=generate(question,evidence,key,model)
        except Exception as e: st.error(f'Generation withheld: {e}')
    if 'generation' in record:
        g=record['generation']; st.caption(f"Generated with {g['model']} | {g['generated_utc']}")
        st.warning('Citation IDs checked, not factual entailment. Read the source abstracts and verify every claim. Not a systematic review.')
        for c in g['answer']['claims']: st.text(c['text']+' '+ ' '.join('['+s+']' for s in c['sources']))
        st.markdown('**Limitations and missing evidence**')
        for x in g['answer']['limitations']: st.text(x)
        st.json(g['usage'])
    st.download_button('Export evidence and answer audit (JSON)',json.dumps({k:v for k,v in record.items() if k!='signature'},ensure_ascii=False,indent=2,allow_nan=False),'research_evidence.json','application/json')
