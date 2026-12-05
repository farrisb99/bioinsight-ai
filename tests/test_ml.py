import numpy as np
import pandas as pd
import pytest
from bioinsight.ml import TopVariance, evaluate


def fixture():
    rng=np.random.default_rng(2); ids=[f'GSM{i}' for i in range(30)]
    y=pd.Series(['control']*15+['case']*15,index=ids)
    x=rng.normal(size=(120,30)); x[:5,15:]+=3
    return pd.DataFrame(x,columns=ids,index=['probe']*120),y


def test_selector_training_only():
    train=np.array([[0,0,1],[1,10,1],[2,20,1]])
    sel=TopVariance(1).fit(train)
    assert sel.indices_.tolist()==[1]
    assert sel.transform(np.array([[10000,3,99999]])).tolist()==[[3]]


def test_oof_and_baseline():
    x,y=fixture(); f,p,s,a=evaluate(x,y,'control','case')
    assert len(f)==10 and len(p)==60 and len(a)==30
    assert a.sample_id.is_unique and p.groupby('model').sample_id.nunique().eq(30).all()
    assert f[f.model=='Dummy baseline'].roc_auc.eq(.5).all()
    assert s.groupby('fold').size().eq(100).all()
    assert f[['roc_auc','sensitivity','specificity']].apply(lambda c:c.between(0,1)).all().all()
    f2,p2,s2,a2=evaluate(x,y,'control','case'); pd.testing.assert_frame_equal(p,p2)


def test_invalid():
    x,y=fixture()
    with pytest.raises(ValueError,match='align'): evaluate(x,y.iloc[::-1],'control','case')
    x.iloc[0,0]=np.nan
    with pytest.raises(ValueError,match='finite'): evaluate(x,y,'control','case')


def test_group_isolation():
    x,y=fixture(); g=pd.Series([f'P{i//2}' for i in range(30)],index=y.index)
    # use pairs of participants; one straddles classes, which is still kept in one fold
    _,_,_,a=evaluate(x,y,'control','case',g)
    assert a.assign(participant=a.sample_id.map(g)).groupby('participant').fold.nunique().eq(1).all()
    with pytest.raises(ValueError,match='distinct'): evaluate(x,y,'control','case',pd.Series('same',index=y.index))


def test_fold_selection_matches_training_only():
    x,y=fixture(); _,_,s,a=evaluate(x,y,'control','case')
    for fold in range(1,6):
        held=a[a.fold==fold].sample_id
        train=x.drop(columns=held).to_numpy().T
        expected=TopVariance().fit(train).indices_
        np.testing.assert_array_equal(s[s.fold==fold].feature_no,expected)
