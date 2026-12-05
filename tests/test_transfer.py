import numpy as np
import pandas as pd
import pytest
from bioinsight.transfer import align_ranks,transfer


def fixture():
    rng=np.random.default_rng(42)
    idx=[f'p{i:03}' for i in range(120)]
    a=pd.DataFrame(rng.normal(size=(120,20)),index=idx,columns=[f'a{i}' for i in range(20)])
    b=pd.DataFrame(rng.normal(size=(120,16)),index=idx,columns=[f'b{i}' for i in range(16)])
    return a,b,pd.Series([0,1]*10,index=a.columns),pd.Series([0,1]*8,index=b.columns)


def test_rank_alignment_and_monotonic_invariance():
    a,b,_,_=fixture(); x,y=align_ranks(a,b)
    z,w=align_ranks(a,b.iloc[::-1]*10+50)
    pd.testing.assert_frame_equal(x,z);pd.testing.assert_frame_equal(y,w)


def test_duplicate_and_unshared_ids_removed():
    a,b,_,_=fixture(); a=pd.concat([a,a.iloc[:1]])
    x,y=align_ranks(a,b.iloc[1:-1]);assert len(x)==118 and x.index.equals(y.index)


def test_reject_overlap_and_missing():
    a,b,_,_=fixture(); b=b.rename(columns={b.columns[0]:a.columns[0]})
    with pytest.raises(ValueError):align_ranks(a,b)
    a,b,_,_=fixture();b.iloc[0,0]=np.nan
    with pytest.raises(ValueError):align_ranks(a,b)


def test_external_labels_cannot_change_predictions_or_features():
    a,b,ya,yb=fixture(); cv,met,p,features,panel=transfer(a,b,ya,yb)
    cv2,met2,p2,features2,panel2=transfer(a,b,ya,1-yb)
    pd.testing.assert_frame_equal(p.drop(columns='actual'),p2.drop(columns='actual'))
    pd.testing.assert_frame_equal(features,features2);pd.testing.assert_frame_equal(cv,cv2)
    assert len(p)==32 and len(panel)==120 and len(features)==100


def test_target_measurements_cannot_change_fitted_features_or_cv():
    a,b,ya,yb=fixture(); cv,_,_,f,_=transfer(a,b,ya,yb)
    cv2,_,_,f2,_=transfer(a,-b,ya,yb)
    pd.testing.assert_frame_equal(cv,cv2);pd.testing.assert_frame_equal(f,f2)
