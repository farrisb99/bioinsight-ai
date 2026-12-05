import pandas as pd
import pytest
from bioinsight.storage import save_record, query, CATALOG, COUNTS, GROUPS, FEATURE, PROVENANCE


def record():
    return {'samples': pd.DataFrame({'diagnosis':['healthy','PD']},index=['GSM1','GSM2']), 'expression':pd.DataFrame([[1.5,None],[0,3]],index=['probe','probe'],columns=['GSM1','GSM2']), 'provenance':{'accession':'GSE1','filename':'GSE1_series_matrix.txt.gz','sha256_compressed_file':'abc'}}


def test_roundtrip(tmp_path):
    p=tmp_path/'db.sqlite'; did,created=save_record(record(),p)
    assert created
    assert len(query(CATALOG,path=p))==1
    assert query(COUNTS,(did,),p).iloc[0].tolist()==[4,1,2,2]
    values=query(FEATURE,(did,'probe'),p)
    assert values.feature_no.tolist()==[0,0,1,1]
    assert values.value.iloc[0]==1.5 and pd.isna(values.value.iloc[1]) and values.value.iloc[2]==0
    assert set(query(GROUPS,(did,'diagnosis'),p).annotation)=={'healthy','PD'}
    assert 'abc' in query(PROVENANCE,(did,),p).iloc[0,0]


def test_idempotent_and_new_version(tmp_path):
    p=tmp_path/'db.sqlite'; r=record(); did,_=save_record(r,p)
    assert save_record(r,p)==(did,False)
    r['provenance']['sha256_compressed_file']='def'
    assert save_record(r,p)==(did+1,True)
    assert len(query(CATALOG,path=p))==2


def test_alignment(tmp_path):
    r=record(); r['expression']=r['expression'].iloc[:,::-1]
    with pytest.raises(ValueError,match='aligned'): save_record(r,tmp_path/'db.sqlite')


def test_query_safety(tmp_path):
    with pytest.raises(ValueError): query('DROP TABLE datasets',path=tmp_path/'db.sqlite')
    p=tmp_path/'db.sqlite'; did,_=save_record(record(),p)
    assert query(FEATURE,(did,"' OR 1=1 --"),p).empty


def test_rollback(tmp_path):
    p=tmp_path/'db.sqlite'; r=record(); r['samples'].columns=['diagnosis']; r['samples']=pd.concat([r['samples'],r['samples']],axis=1)
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError): save_record(r,p)
    assert query(CATALOG,path=p).empty
