import pytest
from unittest.mock import patch, Mock
from bioinsight.core import evaluate_demo, simulate_cohort, FEATURES
from bioinsight.literature import search_literature

def test_cohorts_separate():
    a,b=simulate_cohort(100,42),simulate_cohort(100,43,True)
    assert set(a.sample_id).isdisjoint(b.sample_id)
    assert len(FEATURES)==12 and not a[FEATURES].isna().any().any()

def test_metrics_reproducible():
    a,_=evaluate_demo(); b,_=evaluate_demo()
    assert a.equals(b)
    assert len(a)==4
    assert a['ROC-AUC'].between(0,1).all()
    assert (a.loc[a.Model=='Dummy baseline','ROC-AUC']==0.5).all()

def test_literature_response():
    with patch('bioinsight.literature.requests.get') as get:
        response=Mock(); response.json.return_value={'resultList':{'result':[{'title':'Example','source':'MED','id':'123'}]}}
        get.return_value=response
        assert search_literature('test')[0]['url']=='https://europepmc.org/article/MED/123'
    with pytest.raises(ValueError): search_literature(' ')
