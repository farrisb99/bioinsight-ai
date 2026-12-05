"""Bounded research orchestration. No arbitrary tools, no automatic model retraining."""
from typing import TypedDict
from datetime import datetime, timezone
import json
import re
from bioinsight import rag

DEFAULT_QUERY = 'TITLE_ABS:Parkinson AND TITLE_ABS:blood AND (TITLE_ABS:transcriptomics OR TITLE_ABS:"gene expression")'
RETRY_QUERY = 'TITLE_ABS:Parkinson AND (TITLE_ABS:"gene expression" OR TITLE_ABS:transcriptomics) AND (TITLE_ABS:biomarker OR TITLE_ABS:validation OR TITLE_ABS:classification)'

class State(TypedDict, total=False):
    question: str
    query: str
    retry_query: str
    topic: str
    evidence: list
    local: dict | None
    trace: list
    attempts: int
    candidate_count: int
    route: str
    report: dict
    status: str
    focused: bool


def _log(s, node, **details):
    return [*s.get('trace', []), {'step':node, **details}]


def focused_docs(docs):
    """Require blood, expression and classifier/biomarker/validation concepts in title or abstract.
    Heuristic specific to the default Parkinson's classifier question; not entailment."""
    groups=(r'\b(blood|peripheral blood|leukocytes?|pbmc[s]?)\b',
            r'\b(transcriptom\w*|gene expression|mrna|microarray\w*|rna.seq)\b',
            r'\b(classif\w*|biomarker\w*|diagnos\w*|validat\w*|predict\w*|signature\w*)\b')
    return [d for d in docs if all(re.search(g,d['title']+' '+d['text'],re.I) for g in groups)]


def research(s):
    attempt=s.get('attempts',0)+1
    q=s['query'] if attempt==1 else s['retry_query']
    docs=rag.retrieve(q)
    eligible=rag.filter_topic(docs,s['topic'])
    focused=focused_docs(eligible) if s.get('focused') else eligible
    ranked=rag.rank(s['question'],focused)
    # Retry is a new candidate set, not a silent mixture of conflicting IDs.
    # Keep the stronger set by count; ties retain the original search.
    prior=s.get('evidence',[])
    selected=ranked if len(ranked)>len(prior) or attempt==1 else prior
    return {'evidence':selected,'attempts':attempt,'candidate_count':len(docs),
            'trace':_log(s,'research',attempt=attempt,query=q,candidates=len(docs),topic_matches=len(eligible),concept_matches=len(focused),ranked=len(ranked),retained=len(selected))}


def critic(s):
    count=len(s['evidence'])
    route='retry' if count<3 and s['attempts']<2 else 'analyse'
    return {'route':route,'trace':_log(s,'evidence_critic',retained=count,decision=route,rule='Retry once if fewer than 3 topic-matching ranked abstracts; count is not an evidence quality score.')}


def analyse(s):
    local=s.get('local')
    metrics=None
    if local:
        if local.get('id')!='M1': raise ValueError('Expected allowlisted local aggregate evidence.')
        obj=json.loads(local['text']); metrics=obj['external_metrics']
        assessment=('External discrimination at or below chance by ROC-AUC point estimate; no demonstrated reliable discrimination.' if metrics['roc_auc']<=.5 else 'External ROC-AUC exceeds chance as a point estimate only; clinical validity and uncertainty are unresolved.')
    else:
        assessment='No local transfer run supplied; no model assessment possible.'
    return {'report':{'model_assessment':assessment,'external_metrics':metrics},'trace':_log(s,'model_analyst',local_result=bool(local),assessment=assessment)}


def report(s):
    sufficient=len(s['evidence'])>=3
    status='review_required' if sufficient else 'insufficient_literature'
    result={**s['report'],'status':status,'literature_count':len(s['evidence']),
            'limitations':['Topic match and similarity do not establish claim support or evidence quality.', 'Abstracts only; not a systematic review.', 'No clinical use; no automatic retraining or threshold tuning.', 'Human review required before interpreting the literature or generating an AI synthesis.']}
    return {'status':status,'report':result,'trace':_log(s,'reporting',status=status)}


def build_graph():
    from langgraph.graph import StateGraph, START, END
    graph=StateGraph(State)
    for name,fn in [('research',research),('critic',critic),('analyse',analyse),('report',report)]: graph.add_node(name,fn)
    graph.add_edge(START,'research');graph.add_edge('research','critic')
    graph.add_conditional_edges('critic',lambda s:s['route'],{'retry':'research','analyse':'analyse'})
    graph.add_edge('analyse','report');graph.add_edge('report',END)
    return graph.compile()


def run(question,query,retry_query,topic,local=None,engine='langgraph',focused=False):
    if not question.strip() or len(question)>1500: raise ValueError('Enter a question of 1–1500 characters.')
    if not topic.strip() or len(topic)>150: raise ValueError('Enter a required topic of 1–150 characters.')
    if any(not q.strip() or len(q)>500 for q in (query,retry_query)): raise ValueError('Enter two search queries of 1–500 characters.')
    state:State={'question':question,'query':query,'retry_query':retry_query,'topic':topic,'local':local,'evidence':[],'attempts':0,'trace':[],'focused':bool(focused)}
    if engine=='langgraph':
        state=build_graph().invoke(state,config={'recursion_limit':15})
    elif engine=='python':
        for _ in range(2):
            state.update(research(state));state.update(critic(state))
            if state['route']=='analyse': break
        state.update(analyse(state));state.update(report(state))
    else: raise ValueError('Unknown workflow engine.')
    return {**state,'engine':engine,'completed_utc':datetime.now(timezone.utc).isoformat()}
