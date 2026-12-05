import json
import pytest
from bioinsight import agent, rag, workflow


def packet():
    return {'status':'review_required','evidence':[{'id':f'P{i}','title':'Parkinson blood expression','text':'abstract'} for i in range(1,4)],'local':{'id':'M1','text':json.dumps({'external_metrics':{'roc_auc':.395},'top_model_attributions_log_odds':[],'raw_samples':['never send']})},'report':{'limitations':['exploratory']}}


def call(name,args='{}'):
    return {'choices':[{'finish_reason':'tool_calls','message':{'content':None,'tool_calls':[{'id':'call_'+name,'type':'function','function':{'name':name,'arguments':args}}]}}]}


def final(source='M1'):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'claims':[{'text':'Exploratory result','sources':[source]}],'limitations':['Needs review']})}}]}


def test_tools_and_trace(monkeypatch):
    responses=iter([call('read_model_metrics'),call('read_literature'),final()]); payloads=[]
    def post(path,payload,key):
        assert path=='chat/completions'; payloads.append(json.dumps(payload)); return next(responses)
    monkeypatch.setattr(rag,'_post',post)
    r=agent.run('Why did it fail?',packet(),'mock')
    assert [t['tool'] for t in r['trace']]==['read_model_metrics','read_literature']
    assert '0.395' in payloads[-1] and 'never send' not in payloads[-1]
    assert 'read_model_metrics' not in [t['function']['name'] for t in json.loads(payloads[1])['tools']]

@pytest.mark.parametrize('response',[call('execute_shell'),call('read_literature','{"command":"ls"}'),final()])
def test_invalid_first_response(monkeypatch,response):
    monkeypatch.setattr(rag,'_post',lambda *a:response)
    with pytest.raises(ValueError):agent.run('question',packet(),'mock')


def test_unread_source(monkeypatch):
    responses=iter([call('read_literature'),final('M1')]);monkeypatch.setattr(rag,'_post',lambda *a:next(responses))
    with pytest.raises(ValueError):agent.run('question',packet(),'mock')


def test_insufficient_no_api(monkeypatch):
    p=packet();p['status']='insufficient_literature'
    monkeypatch.setattr(rag,'_post',lambda *a:pytest.fail('API called'))
    with pytest.raises(ValueError):agent.run('question',p,'mock')


def test_concept_gate():
    docs=[{'title':'Parkinson motor progression GWAS','text':'genetic association in blood'}, {'title':'Parkinson blood transcriptomics','text':'classifier validation'}]
    assert workflow.focused_docs(docs)==docs[1:]


def test_concept_retry(monkeypatch):
    irrelevant=[{'id':'P1','title':'Parkinson motor progression','text':'blood GWAS'}]
    relevant=[{'id':f'P{i}','title':'Parkinson blood transcriptomics','text':'classifier validation'} for i in range(1,5)]
    monkeypatch.setattr(rag,'retrieve',lambda q: irrelevant if q=='first' else relevant)
    r=workflow.run('Parkinson blood classifier','first','second','Parkinson',engine='python',focused=True)
    assert r['attempts']==2 and r['trace'][0]['concept_matches']==0 and len(r['evidence'])==4
