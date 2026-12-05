import numpy as np
import pandas as pd
from bioinsight.transfer import transfer
from test_transfer import fixture


def test_explain_preserves_fixed_transfer_results():
    a,b,ya,yb=fixture()
    old=transfer(a,b,ya,yb); new=transfer(a,b,ya,yb,explain=True)
    for x,y in zip(old[:4],new[:4]): pd.testing.assert_frame_equal(x,y)
    assert old[4]==new[4]


def test_additivity_and_score_reconstruction():
    a,b,ya,yb=fixture(); _,_,p,_,_,e=transfer(a,b,ya,yb,explain=True)
    scores=e['scores']; assert e['max_error']<1e-10
    np.testing.assert_allclose(e['base']+e['values'].sum(axis=1),scores.model_log_odds,atol=1e-10)
    np.testing.assert_allclose(scores.reconstructed_score,p[p.model=='Logistic regression'].score,atol=1e-10)
    assert e['values'].shape==(16,100)


def test_background_and_attribution_invariant_to_target_labels():
    a,b,ya,yb=fixture(); *_,e=transfer(a,b,ya,yb,explain=True); *_,f=transfer(a,b,ya,1-yb,explain=True)
    pd.testing.assert_frame_equal(e['values'],f['values']); assert e['base']==f['base']


def test_background_and_development_attributions_invariant_to_target_values():
    a,b,ya,yb=fixture(); *_,e=transfer(a,b,ya,yb,explain=True); *_,f=transfer(a,-b,ya,yb,explain=True)
    assert e['base']==f['base']; np.testing.assert_allclose(e['summary'].development_mean_abs_shap,f['summary'].development_mean_abs_shap)


def test_global_summary_matches_local_values():
    a,b,ya,yb=fixture(); *_,e=transfer(a,b,ya,yb,explain=True)
    np.testing.assert_allclose(e['summary'].mean_abs_shap,e['values'].abs().mean())
