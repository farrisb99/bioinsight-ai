"""Exact interventional linear SHAP on the fitted model's log-odds scale.
Background is exclusively the development training samples in transformed space.
These are model attributions, not causal or biological feature importance.
"""
import numpy as np
import pandas as pd
from scipy.special import expit


def explain_linear(model, X, Y, feature_ids, sample_ids):
    pre = model[:-1]
    train = pre.transform(X)
    test = pre.transform(Y)
    clf = model.named_steps['model']
    if list(clf.classes_) != [0, 1]:
        raise ValueError('Expected binary model with positive class 1.')
    beta = clf.coef_[0]
    mean = train.mean(axis=0)
    base = float(clf.intercept_[0] + mean @ beta)
    phi = (test - mean) * beta
    logits = model.decision_function(Y)
    err = float(np.max(np.abs(base + phi.sum(axis=1) - logits)))
    if not np.allclose(base + phi.sum(axis=1), logits, atol=1e-10, rtol=1e-10):
        raise ValueError('Attribution additivity check failed.')
    names = np.asarray(feature_ids)[model.named_steps['select'].indices_]
    values = pd.DataFrame(phi, index=pd.Index(sample_ids, name='sample_id'), columns=names)
    summary = pd.DataFrame({'feature_id':names, 'coefficient':beta,
        'mean_abs_shap':np.abs(phi).mean(axis=0), 'mean_signed_shap':phi.mean(axis=0),
        'development_mean_abs_shap':np.abs((train-mean)*beta).mean(axis=0),
        'mean_standardised_rank_shift':test.mean(axis=0)-mean})
    scores = pd.DataFrame({'sample_id':sample_ids,'base_log_odds':base,'sum_shap':phi.sum(axis=1),
        'model_log_odds':logits,'reconstructed_score':expit(base+phi.sum(axis=1))})
    return {'values':values,'summary':summary,'scores':scores,'base':base,'max_error':err}
