"""Fixed, exploratory within-cohort validation; no clinical prediction service."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             balanced_accuracy_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TOP = 100

class TopVariance(TransformerMixin, BaseEstimator):
    def __init__(self, k=TOP):
        self.k = k
    def fit(self, X, y=None):
        variance = np.var(X, axis=0)
        eligible = np.flatnonzero(np.isfinite(variance) & (variance > 0))
        if not len(eligible):
            raise ValueError('No variable features in this training fold.')
        self.indices_ = eligible[np.argsort(-variance[eligible], kind='stable')[:self.k]]
        return self
    def transform(self, X):
        return X[:, self.indices_]


def metrics(y, score, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'roc_auc':roc_auc_score(y,score), 'average_precision':average_precision_score(y,score),
            'accuracy':accuracy_score(y,pred), 'balanced_accuracy':balanced_accuracy_score(y,pred),
            'sensitivity':tp/(tp+fn), 'specificity':tn/(tn+fp),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}


def evaluate(expression, labels, negative, positive, groups=None):
    if not labels.index.equals(expression.columns) or not labels.index.is_unique or negative == positive or not labels.isin([negative,positive]).all():
        raise ValueError('Sample IDs and binary labels must align exactly.')
    X = expression.to_numpy(dtype=float).T
    if not np.isfinite(X).all():
        raise ValueError('This version requires a complete finite matrix; missing-value handling is not yet implemented.')
    y = (labels.to_numpy()==positive).astype(int)
    if min(np.bincount(y,minlength=2))<5:
        raise ValueError('At least five samples per group are needed for five-fold evaluation.')
    if groups is not None:
        if not groups.index.equals(labels.index) or groups.isna().any() or groups.astype(str).str.strip().eq('').any():
            raise ValueError('Participant IDs must be complete and aligned.')
        g = groups.astype(str).to_numpy()
        if min(len(set(g[y==c])) for c in [0,1])<5:
            raise ValueError('At least five distinct participant IDs per class are required.')
        splits = StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(X,y,g)
    else:
        g = None
        splits = StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,y)
    predictions, fold_metrics, selected, assignment = [], [], [], []
    for fold,(train,test) in enumerate(splits,1):
        if len(np.unique(y[train]))!=2 or len(np.unique(y[test]))!=2:
            raise ValueError('A fold lacks one class; grouped five-fold evaluation is not feasible with these IDs.')
        if g is not None and set(g[train]) & set(g[test]):
            raise ValueError('Participant leakage detected.')
        assignment.extend({'sample_id':str(labels.index[i]),'fold':fold,'class':int(y[i])} for i in test)
        models = {'Dummy baseline':DummyClassifier(strategy='prior'),
                  'Logistic regression':Pipeline([('select',TopVariance()),('scale',StandardScaler()),('model',LogisticRegression(C=1.0,max_iter=2000,random_state=SEED))])}
        for name, model in models.items():
            model.fit(X[train],y[train])
            prob = model.predict_proba(X[test])[:,1]
            pred = (prob>0.5).astype(int) # ties assigned negative, as stated in UI
            fold_metrics.append({'model':name,'fold':fold,'n_test':len(test),**metrics(y[test],prob,pred)})
            predictions.extend({'model':name,'fold':fold,'sample_id':str(labels.index[i]),'actual':int(y[i]),'score':float(s),'predicted':int(p)} for i,s,p in zip(test,prob,pred))
            if name=='Logistic regression':
                rows=model.named_steps['select'].indices_
                selected.extend({'fold':fold,'feature_no':int(i),'feature_id':str(expression.index[i]),'coefficient':float(c)} for i,c in zip(rows,model.named_steps['model'].coef_[0]))
    p = pd.DataFrame(predictions)
    if any(len(part)!=len(y) or not part.sample_id.is_unique for _,part in p.groupby('model')):
        raise ValueError('Out-of-fold coverage is incomplete or duplicated.')
    return pd.DataFrame(fold_metrics),p,pd.DataFrame(selected),pd.DataFrame(assignment)
