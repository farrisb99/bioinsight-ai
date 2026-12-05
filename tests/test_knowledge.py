import numpy as np
import pytest
from bioinsight import knowledge as k

def doc(i=1,text='Parkinson blood transcriptomics classifier',**kwargs):
    return dict(title=f'Paper {i}',year='2015',url=f'https://europepmc.org/article/MED/{i}',text=text,**kwargs)

def test_store_dedup_and_persistence(tmp_path):
    p=tmp_path/'kb.db'; assert k.save_documents([doc()],'query',p)==1
    assert k.save_documents([doc()],'query',p)==0
    assert k.papers(p)[0]['query']=='query'
    assert len(k.papers(p)[0]['sha256'])==64

def test_atomic_invalid_url(tmp_path):
    p=tmp_path/'kb.db'; bad=doc(2);bad['url']='https://other.org/article/2'
    with pytest.raises(ValueError):k.save_documents([doc(),bad],'query',p)
    assert k.papers(p)==[]

def fake_embed(texts):
    a=np.zeros((len(texts),768))
    for i,t in enumerate(texts):a[i,0 if 'Parkinson' in t else 1]=1
    return a

def test_index_search_refresh(tmp_path,monkeypatch):
    p=tmp_path/'kb.db';monkeypatch.setattr(k,'model_key',lambda:'key');monkeypatch.setattr(k,'embed',fake_embed)
    k.save_documents([doc(),doc(2,'Cancer')],'query',p)
    assert k.index(p)==2;assert k.index(p)==0
    matches=k.search('Parkinson',path=p);assert matches[0]['url']==doc()['url'];assert matches[0]['score']==1
    assert len(k.search('Parkinson','Parkinson',path=p))==1
    k.save_documents([doc(1,'Updated Parkinson text')],'query',p)
    assert len(k.search('Parkinson',path=p))==1
    assert k.index(p)==1;assert len(k.search('Parkinson',path=p))==2

def test_model_version_isolation(tmp_path,monkeypatch):
    p=tmp_path/'kb.db';monkeypatch.setattr(k,'model_key',lambda:'old');monkeypatch.setattr(k,'embed',fake_embed)
    k.save_documents([doc()],'q',p);k.index(p);monkeypatch.setattr(k,'model_key',lambda:'new')
    with pytest.raises(ValueError,match='indexed'):k.search('Parkinson',path=p)
    assert k.index(p)==1

def test_lexical_offline(tmp_path,monkeypatch):
    p=tmp_path/'kb.db';k.save_documents([doc(),doc(2,'Cancer')],'q',p)
    def fail(*a):raise AssertionError('no network')
    monkeypatch.setattr(k,'_request',fail)
    assert k.search('Parkinson','Parkinson','lexical',p)[0]['url']==doc()['url']

def test_vectors_validation():
    for bad in [np.zeros((1,768)),np.ones((1,3)),np.full((1,768),np.nan)]:
        with pytest.raises(ValueError):k._unit(bad,1)
    assert np.linalg.norm(k._unit(np.ones((1,768)),1))==pytest.approx(1)

def test_chunks_and_unique_results(tmp_path,monkeypatch):
    p=tmp_path/'kb.db';monkeypatch.setattr(k,'model_key',lambda:'key');monkeypatch.setattr(k,'embed',fake_embed)
    k.save_documents([doc(text='Parkinson blood '*200)],'q',p);assert len(k.chunks(k.papers(p)[0]))>1
    k.index(p); assert len(k.search('Parkinson',path=p))==1

def test_local_endpoint(monkeypatch):
    calls=[]
    class Resp:
        status_code = 200
        def json(self): return {'embeddings':np.ones((1,768)).tolist()}
    def request(session, method, url, **kw):
        assert not session.trust_env
        calls.append((method,url,kw))
        return Resp()
    monkeypatch.setattr(k.requests.Session,'request',request)
    k.embed(['search_query: x'])
    method, url, kwargs = calls[0]
    assert method == 'POST' and url == 'http://127.0.0.1:11434/api/embed'
    assert kwargs['json']['truncate'] is False and kwargs['allow_redirects'] is False
