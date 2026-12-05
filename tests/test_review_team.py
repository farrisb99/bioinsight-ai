import json
import importlib.util
import pytest
from bioinsight import review_team as rt, local_agent


def local():
    return {'id':'M1','text':json.dumps({'development':'GSE72267','external':'GSE6613','run_utc':'test','internal_fold_means':{'roc_auc':.4792},'external_metrics':{'roc_auc':.3945,'accuracy':.7083},'external_confusion_counts':{'fp':20,'tn':2},'top_model_attributions_log_odds':[{'feature_id':'208451_s_at','mean_abs_shap':2.2568,'development_mean_abs_shap':.4836}], 'raw_samples':'never send'})}


def test_facts_cohort_mapping():
    facts=rt.source_facts(local());a=facts['attributions'][0]
    assert a['development_mean_absolute_SHAP_log_odds']==.4836
    assert a['external_mean_absolute_SHAP_log_odds']==2.2568
    assert 'never send' not in json.dumps(facts)


def reply(obj): return {'done':True,'done_reason':'stop','message':{'content':json.dumps(obj)}}

@pytest.mark.parametrize('engine',['python','langgraph'])
def test_team(monkeypatch,engine):
    if engine=='langgraph' and not importlib.util.find_spec('langgraph'): pytest.skip('LangGraph unavailable')
    answers=iter([reply({'tools':['read_model_metrics','read_model_attributions']}),reply({'claims':[{'text':'Development SHAP 2.2568','sources':['M1']}],'limitations':[]}),reply({'verdict':'contradicted','reason':'Development 0.4836; external 2.2568'})]);payloads=[]
    def req(path,payload):
        assert path=='chat';payloads.append(payload);return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    r=rt.run(local(),engine=engine)
    assert r['status']=='flagged for correction' and len(payloads)==3
    assert r['trace'][-1]['automatic_approval'] is False
    assert all('never send' not in json.dumps(p) for p in payloads)
    assert 'development_mean_absolute_SHAP_log_odds' in json.dumps(payloads[2])
    assert all(p['options']['num_ctx']==4096 for p in payloads)

@pytest.mark.parametrize('row',[[],{'claim_id':2,'verdict':'supported','reason':'x'},{'verdict':True,'reason':'x'},{'verdict':'approved','reason':'x'},{'verdict':'supported','reason':''},{'verdict':'supported','reason':'x'*601}])
def test_invalid_critique(row):
    with pytest.raises(ValueError):rt.validate_critic_item(json.dumps(row))


def test_no_auto_approval():
    s={'review':[{'verdict':'supported'}],'draft':{'answer':{'claims':[{}]}},'trace':[]}
    assert rt.gate(s)['status']=='human review required'
    assert rt.gate(s)['trace'][-1]['automatic_approval'] is False


def test_missing_cohort():
    with pytest.raises(ValueError):rt.source_facts({'id':'M1','text':'{}'})


def test_author_attribution_fields_explicit(monkeypatch):
    answers=iter([reply({'tools':['read_model_metrics','read_model_attributions']}),reply({'claims':[{'text':'External SHAP 2.2568','sources':['M1']}],'limitations':[]}),reply({'verdict':'supported','reason':'External value 2.2568'})]);payloads=[]
    def req(path,payload):
        payloads.append(payload);return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    r=rt.run(local(),engine='python')
    message=json.loads(payloads[1]['messages'][1]['content'])
    attrs=message['tool_outputs']['read_model_attributions']['top_model_attributions_log_odds'][0]
    assert attrs['external_mean_absolute_SHAP_log_odds']==2.2568
    assert attrs['development_mean_absolute_SHAP_log_odds']==.4836
    assert 'mean_abs_shap' not in attrs
    assert r['status']=='human review required'


def test_invalid_review_retry_preserves_claim_id(monkeypatch):
    answers=iter([reply({'tools':['read_model_metrics']}),reply({'claims':[{'text':'External ROC-AUC 0.3945','sources':['M1']}],'limitations':[]}),reply({'claim_id':99,'verdict':'supported','reason':'x'}),reply({'verdict':'supported','reason':'Matches external ROC-AUC.'})]);payloads=[]
    def req(path,payload):
        payloads.append(payload);return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    r=rt.run(local(),engine='python')
    assert len(payloads)==4 and r['review'][0]['claim_id']==1
    assert r['status']=='human review required'
    assert [u['attempt'] for u in r['review_usage']]==[1,2]
    assert 'claim_id' not in payloads[2]['format']['properties']


def test_unavailable_review_not_scientific_verdict(monkeypatch):
    draft={'claims':[{'text':'External ROC-AUC 0.3945','sources':['M1']},{'text':'External accuracy 0.7083','sources':['M1']}],'limitations':[]}
    answers=iter([reply({'tools':['read_model_metrics']}),reply(draft),reply({'verdict':'approved','reason':'x'}),reply({'verdict':'supported','reason':''}),reply({'verdict':'supported','reason':'Matches external accuracy.'})]);payloads=[]
    def req(path,payload):
        payloads.append(payload);return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    r=rt.run(local(),engine='python')
    assert len(payloads)==5 and len(r['review'])==2
    assert r['review'][0]['verdict']=='review unavailable'
    assert r['review'][1]['verdict']=='supported'
    assert r['status']=='review incomplete' and r['trace'][-1]['automatic_approval'] is False


def test_retry_budget_once_across_claims(monkeypatch):
    draft={'claims':[{'text':'External ROC-AUC 0.3945','sources':['M1']} for _ in range(5)],'limitations':[]}
    answers=iter([reply({'tools':['read_model_metrics']}),reply(draft)]+[reply({'verdict':'bad','reason':'x'}) for _ in range(6)]);payloads=[]
    def req(path,payload):
        payloads.append(payload);return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    r=rt.run(local(),engine='python')
    assert len(payloads)==8 and len(r['review'])==5
    assert all(x['review_status']=='unavailable' for x in r['review'])
    assert r['status']=='review incomplete'



def test_service_failure_skips_remaining_claims(monkeypatch):
    draft={'claims':[{'text':'External ROC-AUC 0.3945','sources':['M1']} for _ in range(3)],'limitations':[]}
    answers=iter([reply({'tools':['read_model_metrics']}),reply(draft)]);payloads=[]
    def req(path,payload):
        payloads.append(payload)
        if len(payloads)>2: raise ValueError('Local Ollama unavailable or timed out.')
        return next(answers)
    monkeypatch.setattr(local_agent,'_request',req)
    r=rt.run(local(),engine='python')
    assert len(payloads)==3 and len(r['review'])==3
    assert all(x['review_status']=='unavailable' for x in r['review'])
    assert r['status']=='review incomplete'
