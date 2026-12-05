import numpy as np
import pandas as pd
import pytest
from bioinsight.analytics import load_dataset, select_groups, pca_analysis, compare_groups, bh_adjust
from bioinsight.storage import save_record, connect


def fixture():
    ids = ['GSM'+str(i) for i in range(1,8)]
    meta=pd.DataFrame({'diagnosis':['A']*3+['B']*3+['other']},index=ids)
    expr=pd.DataFrame([[1,2,3,5,6,7,3],[3,1,2,2,4,1,4],[1,1,1,2,2,2,3],[1,2,np.nan,3,4,5,2]],index=['p','p','constant','missing'],columns=ids)
    return meta,expr


def test_load_roundtrip(tmp_path):
    m,x=fixture(); path=tmp_path/'db'; did,_=save_record({'samples':m,'expression':x,'provenance':{'accession':'GSE1','filename':'file','sha256_compressed_file':'hash'}},path)
    mm,xx,p=load_dataset(did,path)
    assert mm.diagnosis.tolist()==m.diagnosis.tolist()
    assert xx.index.tolist()==x.index.tolist() and xx.columns.tolist()==x.columns.tolist()
    np.testing.assert_allclose(xx,x,equal_nan=True)
    assert p['sha256_compressed_file']=='hash'
    with connect(path) as conn: conn.execute('DELETE FROM measurements WHERE feature_no=0 AND sample_no=0')
    with pytest.raises(ValueError,match='grid'): load_dataset(did,path)


def test_groups_and_stats():
    m,x=fixture(); x,l=select_groups(m,x,'diagnosis','A','B')
    assert x.shape==(4,6) and 'GSM7' not in l.index
    r=compare_groups(x,l,'A','B')
    assert r.feature_no.tolist()==[0,1,2,3]
    assert r.mean_difference_b_minus_a.iloc[0]==4
    assert r.status.tolist()==['tested','tested','zero within-group variance','missing/non-finite']
    assert r.fdr_bh.iloc[0]>=r.p_value.iloc[0] and np.isnan(r.fdr_bh.iloc[2])
    reverse=compare_groups(x,l,'B','A')
    assert reverse.mean_difference_b_minus_a.iloc[0]==-4
    np.testing.assert_allclose(reverse.p_value,r.p_value,equal_nan=True)


def test_invalid_groups():
    m,x=fixture()
    with pytest.raises(ValueError): select_groups(m,x,'diagnosis','A','other')
    with pytest.raises(ValueError): select_groups(m,x.iloc[:,::-1],'diagnosis','A','B')


def test_bh():
    np.testing.assert_allclose(bh_adjust([.01,.04,.03,np.nan]),[.03,.04,.04,np.nan],equal_nan=True)


def test_pca():
    m,x=fixture(); x,l=select_groups(m,x,'diagnosis','A','B')
    for scale in (False,True):
        scores,ratios,ids=pca_analysis(x,100,scale)
        assert scores.shape==(6,2) and scores.index.equals(l.index)
        assert 3 not in ids and np.isfinite(scores).all().all()
        assert 0<ratios.sum()<=1.000001


def test_load_dataset_default_workspace_path(tmp_path, monkeypatch):
    data = tmp_path / 'local-data'
    monkeypatch.setenv('BIOINSIGHT_DATA_DIR', str(data))
    with pytest.raises(ValueError, match='Save a dataset first'):
        load_dataset(1)
    assert not data.exists()
    m, x = fixture()
    did, _ = save_record({'samples': m, 'expression': x, 'provenance': {
        'accession': 'GSE1', 'filename': 'file', 'sha256_compressed_file': 'default-path'}})
    mm, xx, p = load_dataset(did)
    assert mm.diagnosis.tolist() == m.diagnosis.tolist()
    np.testing.assert_allclose(xx, x, equal_nan=True)
    assert p['sha256_compressed_file'] == 'default-path'
