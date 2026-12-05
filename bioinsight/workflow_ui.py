"""Human-reviewed workflow; free graph or Python engine, optional paid synthesis."""
import json, os
from importlib.util import find_spec
import streamlit as st
from bioinsight import rag,workflow,agent,local_agent,structured_agent


def render():
    st.header('Scientific research workflow lab')
    st.caption('Bounded specialist tool workflow: research → evidence critic → optional retry → model analyst → report. Research only.')
    st.info('Free mode sends the search query to Europe PMC. No LLM calls are made during the workflow. Optional synthesis after review requires a separate API approval.')
    available=find_spec('langgraph') is not None
    engine=st.radio('Orchestration engine',['LangGraph','Python fallback'] if available else ['Python fallback'])
    if not available: st.caption('Install langgraph>=1,<2 and restart to enable graph execution. Python fallback uses the same nodes and routing rules.')
    question=st.text_area('Research question','Why might blood transcriptomic classifiers for Parkinson’s disease fail to generalise across cohorts?',max_chars=1500)
    topic=st.text_input('Required topic phrase(s)','Parkinson, Parkinsons',max_chars=150)
    focused=st.checkbox('Require blood, expression and classifier/biomarker concepts (default Parkinson research focus)',value=True)
    st.caption('Turn off the concept gate for unrelated questions. Matching concepts is not proof of claim support.')
    q=st.text_input('Primary literature query',workflow.DEFAULT_QUERY,max_chars=500)
    retry=st.text_input('Approved fallback query',workflow.RETRY_QUERY,max_chars=500)
    local=rag.model_evidence(st.session_state.get('transfer_result'))
    include=st.checkbox('Include latest aggregate transfer metrics',value=bool(local),disabled=not bool(local),key='workflow_include_'+(json.loads(local['text'])['run_utc'] if local else 'absent'))
    local=local if include else None
    with st.expander('Local model-only diagnostic (no literature server)',expanded=False):
        st.caption('Test two-step LLM tool planning and synthesis on local aggregate metrics only. No Europe PMC or OpenAI request. No biological claims without literature.')
        diagnostic_model=st.selectbox('Diagnostic local model',local_agent.MODELS,key='diag_model')
        diagnostic_ok=st.checkbox('I approve local inference on the latest aggregate results.',key='diag_ok')
        if not local: st.info('Include the latest transfer metrics above; rerun Cross-study transfer lab if necessary.')
        if st.button('Run model-only diagnostic',disabled=not (local and diagnostic_ok)):
            st.session_state.pop('local_diag',None)
            try:
                with st.spinner('Planning and analysing local aggregate model results…'):
                    result=structured_agent.run('Assess the local classification model: explain ROC-AUC, accuracy, sensitivity, specificity and limitations without inventing causes.',{'local':local,'report':{'limitations':['Exploratory model only. No literature or clinical use.']}},diagnostic_model,model_only=True)
                st.session_state.local_diag={'source':local['text'],'result':result}
            except Exception as e: st.error(f'Diagnostic stopped: {e}')
        diag=st.session_state.get('local_diag')
        if local and diag and diag['source']==local['text']:
            _show_agent(diag['result'])
            st.download_button('Export diagnostic audit',json.dumps(diag['result'],indent=2,ensure_ascii=False),'local_diagnostic.json','application/json')
    if local: st.success('Local aggregate transfer results included (M1).')
    if not local: st.caption('Rerun the fixed Cross-study transfer lab in this session to supply aggregate model results.')
    sig=(engine,question,topic,q,retry,focused,local['text'] if local else None)
    approved=st.checkbox('I reviewed the question, required topic and both public search queries.')
    if st.button('Run research workflow',disabled=not approved):
        st.session_state.pop('workflow_record',None)
        try:
            with st.spinner('Running bounded research and review steps…'):
                result=workflow.run(question,q,retry,topic,local,'langgraph' if engine=='LangGraph' else 'python',focused=focused)
            st.session_state.workflow_record={'signature':sig,'result':result}
        except Exception as e: st.error(f'Workflow stopped: {e}')
    record=st.session_state.get('workflow_record')
    if not record or record['signature']!=sig:return
    r=record['result']
    st.subheader('Execution trace'); st.dataframe(r['trace'],width='stretch')
    if r['status']=='insufficient_literature': st.warning('Fewer than three topic-matched abstracts after the bounded retry. AI synthesis withheld; refine the query.')
    else: st.success('Evidence packet ready for human review. Topic match is not proof of support.')
    st.subheader('Scientific assessment');st.write(r['report']['model_assessment'])
    if r['report']['external_metrics']: st.json(r['report']['external_metrics'])
    for item in r['report']['limitations']: st.write(item)
    st.subheader('Evidence for review')
    evidence=r['evidence']+([r['local']] if r['local'] else [])
    for d in evidence:
        with st.expander(f"[{d['id']}] {d['title']}"):
            if d['url']: st.link_button('Open source',d['url']);st.caption(f"Similarity {d['score']:.3f}; abstract only")
            else: st.caption('Local aggregate output, not a publication.')
            st.text(d['text'])
    st.subheader('Optional LLM synthesis')
    review=st.checkbox('I reviewed the selected sources and approve sending the question, public abstracts and included aggregate results to OpenAI (paid).')
    key=os.environ.get('OPENAI_API_KEY');model=st.text_input('OpenAI model','gpt-4.1-mini',max_chars=80)
    if not key: st.caption('No API key detected. The workflow and audit export remain free.')
    if st.button('Generate cited synthesis',disabled=not (key and review and r['status']=='review_required')):
        record.pop('generation',None)
        try: record['generation']=rag.generate(question,evidence,key,model)
        except Exception as e: st.error(f'Synthesis withheld: {e}')
    if 'generation' in record:
        g=record['generation'];st.warning('Citation IDs checked only; verify that each source supports its claim.')
        for c in g['answer']['claims']: st.text(c['text']+' '+ ' '.join('['+s+']' for s in c['sources']))
        for x in g['answer']['limitations']:st.text(x)
        st.json(g['usage'])
    st.subheader('LLM tool-calling agent')
    provider=st.radio('Agent provider',['Ollama (local, no API charges)','OpenAI (paid)'])
    if provider.startswith('Ollama'):
        local_model=st.selectbox('Local model',local_agent.MODELS)
        st.caption('Local Ollama only: 127.0.0.1:11434. No OpenAI API key required. Model download and public literature retrieval need internet; inference is local.')
        routing=st.radio('Local tool selection',['Structured JSON planning (recommended)','Native tool calling (experimental)'])
        if st.button('Check Ollama connection'):
            try:
                models=local_agent.installed_models()
                st.success('Ollama connected. Installed supported models: '+(', '.join(models) if models else 'none; pull qwen3:4b first.'))
            except Exception as e: st.error(str(e))
    else: local_model=None; routing=None
    st.caption('The model selects read-only tools over this reviewed evidence packet. Structured mode uses two model requests and at most four read-only tools; native mode uses at most six requests including one retry. No raw samples, shell commands, database writes or retraining.')
    agent_review=st.checkbox('I reviewed the evidence and approve local inference.' if local_model else 'I approve paid agent requests using this question, reviewed abstracts and selected aggregate results.',key='agent_approval_'+provider)
    if st.button('Run scientific tool-calling agent',disabled=not ((local_model or key) and agent_review and r['status']=='review_required')):
        record.pop('agent',None)
        try:
            with st.spinner('Running bounded tool calls…'):
                record['agent']=(structured_agent.run(question,r,local_model) if routing.startswith('Structured') else local_agent.run(question,r,local_model)) if local_model else agent.run(question,r,key,model)
        except Exception as e: st.error(f'Agent stopped: {e}')
    if 'agent' in record:
        _show_agent(record['agent'])
    st.download_button('Export workflow audit (JSON)',json.dumps({k:v for k,v in record.items() if k!='signature'},indent=2,ensure_ascii=False,allow_nan=False),'research_workflow.json','application/json')


def _show_agent(a):
    st.caption(f"Completed run: {a.get('provider','OpenAI')} / {a['model']} | {a.get('routing','Native tool calling')}")
    st.dataframe(a['trace'],width='stretch')
    st.warning('Citation IDs checked only. Verify each claim against the evidence; no clinical use.')
    for c in a['answer']['claims']: st.text(c['text']+' '+ ' '.join('['+x+']' for x in c['sources']))
    for x in a['answer']['limitations']: st.text(x)
    st.json(a['usage'])
