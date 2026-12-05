"""Streamlit exploratory ML workspace for stored public GEO cohorts."""
import json
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
import sklearn
from sklearn.metrics import roc_curve, confusion_matrix
from bioinsight.analytics import load_dataset, select_groups
from bioinsight.storage import query, CATALOG
from bioinsight.ml import evaluate, TOP, SEED


def render():
    st.header('Machine learning studio')
    st.warning('Exploratory internal evaluation only. No clinical predictions or external validation. Submitted preprocessing, confounders and participant independence may affect results; previous exploratory inspection means this is not a blinded confirmatory test.')
    catalog=query(CATALOG)
    if catalog.empty:
        st.info('Save a GEO expression matrix first.'); return
    names={r.dataset_id:f'{r.accession} · {r.filename} · version {r.dataset_id}' for r in catalog.itertuples()}
    did=st.selectbox('Stored cohort',list(names),format_func=names.get,key='ml_did')
    if st.button('Load cohort for modelling'):
        st.session_state.pop('ml_loaded',None); st.session_state.pop('ml_result',None)
        try:
            with st.spinner('Loading stored expression matrix…'):
                st.session_state.ml_loaded=(did,load_dataset(did))
        except Exception as exc: st.error(str(exc))
    loaded=st.session_state.get('ml_loaded')
    if not loaded or loaded[0]!=did: return
    metadata,expression,provenance=loaded[1]
    fields=[f for f in metadata if 2<=metadata[f].replace('',None).nunique()<=50]
    if not fields: st.info('No suitable grouping annotations.'); return
    default=next((i for i,f in enumerate(fields) if metadata[f].fillna('').astype(str).str.lower().str.startswith('diagnosis:').any()),0)
    field=st.selectbox('Outcome annotation',fields,index=default,key=f'ml_field_{did}')
    values=sorted(v for v in metadata[field].dropna().unique() if str(v).strip())
    st.dataframe(metadata[field].value_counts(dropna=False).rename_axis('annotation').reset_index(name='samples'),hide_index=True,width='stretch')
    with st.expander('Inspect potential confounders (descriptive only)'):
        other=[f for f in fields if f!=field]
        if other:
            cov=st.selectbox('Metadata field to compare with outcome',other,key=f'ml_cov_{did}_{field}')
            st.dataframe(pd.crosstab(metadata[cov].fillna('(missing)'),metadata[field].fillna('(missing)')),width='stretch')
            st.caption('This is not adjustment for confounding. Missing or unavailable annotations limit investigation.')
        else: st.info('No additional categorical annotations found.')
    with st.form(f'ml_form_{did}_{field}'):
        a=st.selectbox('Negative / reference class',values)
        b=st.selectbox('Positive / comparison class',values,index=1)
        group_field=st.selectbox('Participant identifier (only choose a verified participant ID field)',[None]+[f for f in metadata if f!=field],format_func=lambda f:'None — sample-level exploratory splits' if f is None else f)
        st.caption(f'Fixed five-fold stratified evaluation, seed {SEED}, up to {TOP} highest-variance training features, training-only scaling, logistic regression C=1, positive score >0.5. No hyperparameter tuning.')
        confirmed=st.checkbox('I reviewed class labels and participant-ID availability; sample-level splits may contain related participants if IDs are unknown.')
        run=st.form_submit_button('Run exploratory cross-validation')
    if run:
        st.session_state.pop('ml_result',None)
        try:
            if not confirmed: raise ValueError('Review and confirm labels first.')
            x,l=select_groups(metadata,expression,field,a,b)
            groups=metadata.loc[l.index,group_field] if group_field else None
            with st.spinner('Fitting separate models in five training folds…'):
                f,p,s,assign=evaluate(x,l,a,b,groups)
            manifest={'dataset_id':int(did),'source':provenance,'run_utc':datetime.now(timezone.utc).isoformat(),'outcome_field':field,'negative':a,'positive':b,'participant_field':group_field,'split':'StratifiedGroupKFold' if group_field else 'StratifiedKFold','folds':5,'seed':SEED,'feature_selection':'training-only highest variance, stable feature-row order','max_features':TOP,'scaling':'training-only StandardScaler','models':['DummyClassifier prior','LogisticRegression C=1 max_iter=2000'],'threshold':'score > 0.5','sklearn_version':sklearn.__version__,'numpy_version':np.__version__,'sample_fold_assignments':assign.to_dict('records'),'excluded_sample_ids':metadata.index[~metadata.index.isin(l.index)].tolist(),'limitations':'exploratory internal CV; no independent cohort, clinical claims, or confounder adjustment; unknown upstream preprocessing and possible related samples'}
            st.session_state.ml_result=(did,field,f,p,s,manifest)
        except Exception as exc: st.error(f'Evaluation failed: {exc}')
    result=st.session_state.get('ml_result')
    if not result or result[:2]!=(did,field): return
    _,_,f,p,s,m=result
    st.success(f'Last completed run: {m["negative"]} vs {m["positive"]}. Change settings and rerun to update.')
    summary, curves, features, audit=st.tabs(['Performance','ROC & confusion matrices','Feature stability','Evaluation audit'])
    with summary:
        cols=['roc_auc','average_precision','accuracy','balanced_accuracy','sensitivity','specificity']
        st.caption('Unweighted mean and standard deviation across five test folds. Fold SD is descriptive, not a confidence interval.')
        st.dataframe(f.groupby('model')[cols].mean().round(3),width='stretch')
        st.dataframe(f.groupby('model')[cols].std().round(3),width='stretch')
        st.dataframe(f.round(3),hide_index=True,width='stretch')
        st.download_button('Export fold metrics',f.to_csv(index=False),'ml_fold_metrics.csv','text/csv')
    with curves:
        frames=[]
        for name,part in p.groupby('model'):
            fp,tp,_=roc_curve(part.actual,part.score)
            frames.append(pd.DataFrame({'False positive rate':fp,'True positive rate':tp,'model':name}))
        st.plotly_chart(px.line(pd.concat(frames),x='False positive rate',y='True positive rate',color='model'),width='stretch')
        st.caption('Pooled out-of-fold ROC is descriptive; scores come from different fitted models. Use the fold-wise metrics above for the primary comparison.')
        for name,part in p.groupby('model'):
            cm=confusion_matrix(part.actual,part.predicted,labels=[0,1]); st.markdown(f'**{name}**')
            st.dataframe(pd.DataFrame(cm,index=['Actual negative','Actual positive'],columns=['Predicted negative','Predicted positive']),width='stretch')
        st.download_button('Export out-of-fold predictions',p.to_csv(index=False),'ml_oof_predictions.csv','text/csv')
    with features:
        stability=s.assign(abs_coefficient=s.coefficient.abs()).groupby(['feature_no','feature_id'],as_index=False).agg(folds_selected=('fold','nunique'),mean_abs_coefficient=('abs_coefficient','mean')).sort_values(['folds_selected','mean_abs_coefficient'],ascending=False)
        st.caption('These are training-variance selections and standardised logistic coefficients, not validated biomarkers or causal effects.')
        st.dataframe(stability.head(100),hide_index=True,width='stretch')
        st.download_button('Export fold feature selections',s.to_csv(index=False),'ml_features.csv','text/csv')
    with audit:
        st.json(m)
        st.download_button('Export evaluation manifest',json.dumps(m,indent=2,ensure_ascii=False),'ml_manifest.json','application/json')
