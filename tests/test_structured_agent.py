import json
import pytest
from bioinsight import structured_agent as sa,local_agent
from test_agent import packet

def response(obj):
    return {'done':True,'done_reason':'stop','message':{'content':json.dumps(obj)}}

def test_model_only(monkeypatch):
    payloads=[]
    answers=iter([response({'tools':['read_model_metrics']}),response({'claims':[{'text':'AUC 0.395','sources':['M1']}],'limitations':[]})])
    def req(path,payload):
        assert path=='chat';payloads.append(payload);return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    result=sa.run('Assess model',packet(),model_only=True)
    assert len(payloads)==2 and all('tools' not in p and p['options']['num_ctx']==4096 for p in payloads)
    assert 'read_literature' not in json.dumps(payloads[0])
    assert 'never send' not in json.dumps(payloads) and '0.395' in json.dumps(payloads[1])
    assert result['trace'][0]['tool']=='read_model_metrics' and result['model_only']
    assert 'No literature' in result['answer']['limitations'][-1]

@pytest.mark.parametrize('plan',[{'tools':[]},{'tools':['shell']},{'tools':['read_model_metrics','read_model_metrics']},{'tools':['read_review_limits']},{'tools':['read_literature']},{'tools':['read_model_attributions']},{'tools':[{}]},{'tools':['read_model_metrics'],'extra':1}])
def test_bad_plans(monkeypatch,plan):
    calls=[]
    def req(*a): calls.append(a);return response(plan)
    monkeypatch.setattr(local_agent,'_request',req)
    with pytest.raises(ValueError): sa.run('Assess model',packet(),model_only=True)
    assert len(calls)==1

def test_reviewed_full(monkeypatch):
    answers=iter([response({'tools':['read_literature','read_model_metrics']}),response({'claims':[{'text':'Evidence','sources':['P1','M1']}],'limitations':[]})])
    monkeypatch.setattr(local_agent,'_request',lambda *a:next(answers))
    r=sa.run('Assess model',packet())
    assert len(r['trace'])==2 and not r['model_only']

def test_unknown_source(monkeypatch):
    answers=iter([response({'tools':['read_literature']}),response({'claims':[{'text':'Evidence','sources':['M1']}],'limitations':[]})])
    monkeypatch.setattr(local_agent,'_request',lambda *a:next(answers))
    with pytest.raises(ValueError,match='citation'): sa.run('Assess model',packet())

def test_incomplete(monkeypatch):
    monkeypatch.setattr(local_agent,'_request',lambda *a:{'done':True,'done_reason':'length'})
    with pytest.raises(ValueError,match='plan incomplete'):sa.run('Assess model',packet())

def test_no_local(monkeypatch):
    p=packet();p['local']=None
    monkeypatch.setattr(local_agent,'_request',lambda *a:pytest.fail('Unexpected inference'))
    with pytest.raises(ValueError):sa.run('Assess model',p,model_only=True)
