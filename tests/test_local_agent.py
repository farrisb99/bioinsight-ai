import json
import pytest
from bioinsight import local_agent as la
from test_agent import packet

def call(name,args=None):
    return {'done':True,'done_reason':'stop','message':{'role':'assistant','content':'','tool_calls':[{'function':{'name':name,'arguments':{} if args is None else args}}]}}

def final(source='M1'):
    return {'done':True,'done_reason':'stop','message':{'role':'assistant','content':json.dumps({'claims':[{'text':'Exploratory result','sources':[source]}],'limitations':['Review needed']})}}

def test_local_tools(monkeypatch):
    responses=iter([call('read_model_metrics'),call('read_literature'),final()]); payloads=[]
    def request(path,payload):
        assert path=='chat';payloads.append(json.dumps(payload));return next(responses)
    monkeypatch.setattr(la,'_request',request)
    result=la.run('Why did it fail?',packet())
    assert result['provider']=='Ollama local'
    assert [x['tool'] for x in result['trace']]==['read_model_metrics','read_literature']
    assert '0.395' in payloads[-1] and 'never send' not in payloads[-1]
    assert 'read_model_metrics' not in [x['function']['name'] for x in json.loads(payloads[1])['tools']]

@pytest.mark.parametrize('response',[call('execute_shell'),call('read_literature',{'command':'ls'}),final()])
def test_reject(monkeypatch,response):
    monkeypatch.setattr(la,'_request',lambda *a:response)
    with pytest.raises(ValueError):la.run('question',packet())

def test_unread_source(monkeypatch):
    responses=iter([call('read_literature'),final()]);monkeypatch.setattr(la,'_request',lambda *a:next(responses))
    with pytest.raises(ValueError):la.run('question',packet())

def test_no_cloud_or_insufficient(monkeypatch):
    monkeypatch.setattr(la,'_request',lambda *a:pytest.fail('API called'))
    with pytest.raises(ValueError):la.run('question',packet(),'qwen3-cloud')
    p=packet();p['status']='insufficient_literature'
    with pytest.raises(ValueError):la.run('question',p)


def test_length_retry_discards_partial(monkeypatch):
    truncated={'done':True,'done_reason':'length','eval_count':2048,'message':call('execute_shell')['message']}
    responses=iter([call('read_model_metrics'),truncated,final()]); payloads=[]
    def request(path,payload):
        payloads.append(json.loads(json.dumps(payload)));return next(responses)
    monkeypatch.setattr(la,'_request',request)
    result=la.run('Why did it fail?',packet())
    assert [p['options']['num_predict'] for p in payloads]==[2048,2048,4096]
    assert payloads[1]['messages']==payloads[2]['messages']
    assert payloads[2]['options']['num_ctx']==16384
    assert [t['tool'] for t in result['trace']]==['read_model_metrics','generation retry']
    assert result['usage'][1]['done_reason']=='length'


def test_retry_budget_and_diagnostics(monkeypatch):
    requests=[]
    def request(path,payload):
        requests.append(payload)
        return {'done':True,'done_reason':'length','eval_count':payload['options']['num_predict']}
    monkeypatch.setattr(la,'_request',request)
    with pytest.raises(ValueError,match='generated=4096.*Retry used: True'):
        la.run('question',packet())
    assert len(requests)==2


def test_other_incomplete_no_retry(monkeypatch):
    requests=[]
    def request(path,payload):
        requests.append(payload);return {'done':False,'done_reason':'error'}
    monkeypatch.setattr(la,'_request',request)
    with pytest.raises(ValueError,match="reason='error'"):
        la.run('question',packet())
    assert len(requests)==1


def test_six_request_absolute_bound(monkeypatch):
    responses=iter([{'done':True,'done_reason':'length'},call('read_model_metrics'),call('read_literature'),call('read_model_attributions'),call('read_review_limits'),final()]); payloads=[]
    def request(path,payload):
        payloads.append(json.loads(json.dumps(payload)));return next(responses)
    monkeypatch.setattr(la,'_request',request)
    result=la.run('question',packet())
    assert len(payloads)==6 and len(result['usage'])==6
    assert 'tools' not in payloads[-1] and payloads[-1]['format']=='json'
