import json
import pytest
from bioinsight import rag

DOC={'id':'P1','title':'Parkinson blood','text':'Blood transcriptomics biomarkers','url':'https://europepmc.org/article/MED/123','year':'2020'}

def test_retrieve_filters(monkeypatch):
    good={'title':'<b>Parkinson</b>','abstract':'<p>Blood &amp; RNA</p>','doi':'x','url':DOC['url']}
    monkeypatch.setattr(rag,'search_literature',lambda *a,**k:[good,good,{**good,'doi':'y','abstract':''},{**good,'doi':'z','url':'https://bad.test'}])
    d=rag.retrieve('Parkinson'); assert len(d)==1 and d[0]['text']=='Blood & RNA' and d[0]['id']=='P1'

def test_local_rank():
    d=[DOC,{**DOC,'id':'P2','title':'Astronomy','text':'Stars planets'}]
    assert rag.rank('Parkinson blood',d)[0]['id']=='P1'
    assert rag.rank('unrelatedterm',d)==[]

def test_semantic_rank(monkeypatch):
    monkeypatch.setattr(rag,'_post',lambda *a: {'data':[{'index':1,'embedding':[1,0]},{'index':0,'embedding':[1,0]}]})
    assert rag.rank('query',[DOC],'semantic','test')[0]['score']==1

def test_unknown_citation():
    with pytest.raises(ValueError): rag.validate_answer(json.dumps({'claims':[{'text':'claim','sources':['P99']}],'limitations':[]}),[DOC])

def test_valid_answer():
    answer={'claims':[{'text':'claim','sources':['P1']}],'limitations':['Abstract only']}
    assert rag.validate_answer(json.dumps(answer),[DOC])==answer

def test_no_evidence():
    with pytest.raises(ValueError): rag.generate('question',[],'test')

def test_generation(monkeypatch):
    def post(path,payload,key):
        assert path=='responses' and payload['store'] is False and 'P1' in payload['input']
        return {'status':'completed','model':'mock','output':[{'type':'message','content':[{'type':'output_text','text':json.dumps({'claims':[],'limitations':['Insufficient evidence']})}]}]}
    monkeypatch.setattr(rag,'_post',post)
    assert rag.generate('question',[DOC],'test')['answer']['claims']==[]

def test_local_evidence_excludes_sample_ids():
    import pandas as pd
    row={'model':'Logistic regression',**dict.fromkeys(['roc_auc','average_precision','accuracy','balanced_accuracy','sensitivity','specificity'],0.4)}
    cv=pd.DataFrame([row]); met=pd.DataFrame([{**row,'tn':2,'fp':20,'fn':1,'tp':49}])
    summary=pd.DataFrame([{'feature_id':'probe1','mean_abs_shap':2.,'development_mean_abs_shap':.5}])
    result=(None,cv,met,{'sample_id':'secret-test-id'},None,{'run_utc':'test','sample_ids':['secret-test-id']},{'summary':summary})
    d=rag.model_evidence(result); assert d['id']=='M1' and 'secret-test-id' not in d['text'] and json.loads(d['text'])['external_confusion_counts']['fp']==20
