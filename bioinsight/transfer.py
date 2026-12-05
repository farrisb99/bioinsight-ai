"""Exploratory fixed cross-study transfer of shared Affymetrix probe ranks."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from bioinsight.explain import explain_linear
from bioinsight.ml import TopVariance, TOP, SEED, metrics, evaluate


def align_ranks(train, test):
    if not train.columns.is_unique or not test.columns.is_unique or set(train.columns)&set(test.columns):
        raise ValueError('Unique, non-overlapping sample accessions required.')
    # Only identifier availability determines the panel; never target expression or labels.
    a=train.index[~train.index.duplicated(keep=False)]
    b=test.index[~test.index.duplicated(keep=False)]
    panel=sorted(set(a)&set(b))
    if len(panel)<TOP:
        raise ValueError(f'At least {TOP} shared unique probe IDs required.')
    def convert(frame):
        x=frame.loc[panel].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError('Shared probe panel contains non-finite values; no automatic exclusions or imputation.')
        return pd.DataFrame((rankdata(x,axis=0,method='average')-0.5)/len(panel),index=pd.Index(panel,name='feature_id'),columns=frame.columns)
    return convert(train),convert(test)


def transfer(train, target, train_labels, target_labels, explain=False):
    for x,y in [(train,train_labels),(target,target_labels)]:
        if not x.columns.equals(y.index) or not y.isin([0,1]).all() or min(int((y==0).sum()),int((y==1).sum()))<5:
            raise ValueError('Aligned binary labels with at least five samples per class required.')
    a,b=align_ranks(train,target)
    cv,_,_,_=evaluate(a,train_labels,0,1)
    X=a.to_numpy().T; Y=b.to_numpy().T
    models={'Dummy baseline':DummyClassifier(strategy='prior'), 'Logistic regression':Pipeline([('select',TopVariance()),('scale',StandardScaler()),('model',LogisticRegression(C=1.0,max_iter=2000,random_state=SEED))])}
    results=[]; preds=[]; chosen=[]
    for name,model in models.items():
        model.fit(X,train_labels.to_numpy())
        score=model.predict_proba(Y)[:,1]; pred=(score>0.5).astype(int)
        results.append({'model':name,**metrics(target_labels.to_numpy(),score,pred)})
        preds.extend({'model':name,'sample_id':str(i),'actual':int(y),'score':float(s),'predicted':int(p)} for i,y,s,p in zip(target_labels.index,target_labels,score,pred))
        if name=='Logistic regression':
            chosen=pd.DataFrame({'feature_id':a.index[model.named_steps['select'].indices_],'coefficient':model.named_steps['model'].coef_[0]})
            if explain:
                explanation=explain_linear(model,X,Y,a.index,target_labels.index)
    result=(cv,pd.DataFrame(results),pd.DataFrame(preds),chosen,list(a.index))
    return (*result,explanation) if explain else result
