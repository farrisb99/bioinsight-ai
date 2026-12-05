import json
import pytest
from bioinsight import rag, workflow


def doc(i, title='Parkinson blood'):
    return {'id':f'P{i}','title':title,'text':'Blood transcriptomics classifier validation','url':f'https://europepmc.org/article/MED/{i}','year':'2025'}


def test_topic_gate():
    docs=[doc(1,"Parkinson’s disease"),doc(2,'Lung cancer'),doc(3,'Parkinsonism'),doc(4,'Parkinsons disease')]
    assert [d['id'] for d in rag.filter_topic(docs,'Parkinson, Parkinsons')]==['P1','P4']


def test_retry_then_report(monkeypatch):
    calls=[]
    def retrieve(q):
        calls.append(q)
        return [doc(1)] if q=='first' else [doc(i) for i in range(1,5)]
    monkeypatch.setattr(rag,'retrieve',retrieve)
    r=workflow.run('Parkinson blood','first','second','Parkinson',engine='python')
    assert calls==['first','second'] and r['status']=='review_required' and len(r['evidence'])==4
    assert len(r['trace'])==6 and r['report']['external_metrics'] is None


def test_no_retry_when_enough(monkeypatch):
    monkeypatch.setattr(rag,'retrieve',lambda q:[doc(i) for i in range(1,5)])
    r=workflow.run('Parkinson blood','first','second','Parkinson',engine='python')
    assert r['attempts']==1 and r['status']=='review_required'


def test_abstains_and_retains_better_first_set(monkeypatch):
    monkeypatch.setattr(rag,'retrieve',lambda q:[doc(1),doc(2)] if q=='first' else [doc(3,'Cancer')])
    r=workflow.run('Parkinson blood','first','second','Parkinson',engine='python')
    assert r['attempts']==2 and r['status']=='insufficient_literature' and len(r['evidence'])==2


def test_local_model_assessment(monkeypatch):
    monkeypatch.setattr(rag,'retrieve',lambda q:[])
    local={'id':'M1','text':json.dumps({'external_metrics':{'roc_auc':.395}})}
    r=workflow.run('Parkinson blood','first','second','Parkinson',local,engine='python')
    assert 'below chance' in r['report']['model_assessment'] and r['report']['external_metrics']['roc_auc']==.395


def test_graph_equivalence(monkeypatch):
    pytest.importorskip('langgraph.graph')
    monkeypatch.setattr(rag,'retrieve',lambda q:[doc(i) for i in range(1,5)] if q=='second' else [])
    args=('Parkinson blood','first','second','Parkinson')
    a=workflow.run(*args,engine='python');b=workflow.run(*args,engine='langgraph')
    for field in ('status','evidence','attempts','trace','report'): assert a[field]==b[field]
