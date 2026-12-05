"""Fixed GSE72267 -> GSE6613 exploratory transfer workspace."""
import json
from datetime import datetime,timezone
import pandas as pd
import streamlit as st
import plotly.express as px
import sklearn, scipy, numpy as np
from sklearn.metrics import roc_curve
from bioinsight.storage import CATALOG,query
from bioinsight.analytics import load_dataset,select_groups
from bioinsight.transfer import transfer
from bioinsight.explain_ui import render_explanations


def labels_ui(meta,expr,key):
    fields=[f for f in meta if 2<=meta[f].replace('',None).nunique()<=50]
    if not fields: raise ValueError('No suitable categorical metadata fields.')
    default=next((i for i,f in enumerate(fields) if meta[f].astype(str).str.contains('parkinson',case=False).any() and meta[f].astype(str).str.contains('healthy',case=False).any()),0)
    field=st.selectbox('Outcome annotation',fields,index=default,key=key+'field')
    vals=sorted(v for v in meta[field].dropna().unique() if str(v).strip())
    aidx=next((i for i,v in enumerate(vals) if 'healthy' in v.lower()),0)
    bidx=next((i for i,v in enumerate(vals) if 'parkinson' in v.lower()),1)
    a=st.selectbox('Healthy control label',vals,index=aidx,key=key+'a')
    b=st.selectbox('Parkinson disease label',vals,index=bidx,key=key+'b')
    st.dataframe(meta[field].value_counts(dropna=False).rename_axis('annotation').reset_index(name='samples'),hide_index=True,width='stretch')
    x,l=select_groups(meta,expr,field,a,b)
    st.caption(f'Included {len(l)} samples; excluded {len(meta)-len(l)} samples. Only the two exact selected labels are included.')
    return x,(l==b).astype(int),{'field':field,'negative':a,'positive':b,'excluded_sample_ids':meta.index[~meta.index.isin(l.index)].tolist()}


def render():
    st.header('Cross-study transfer lab')
    st.warning('Exploratory research only. This is a new rank-based pipeline, not external validation of the original v0.6 fitted models. Shared probe names and ranks do not establish analytical equivalence; participant independence, confounding, and upstream processing remain limitations.')
    st.write('Fixed direction: GSE72267 (GPL571, RMA) → GSE6613 (GPL96, MAS5). Within-sample ranks on shared unique probe IDs reduce scale dependence, but cannot remove all platform or processing effects.')
    cat=query(CATALOG)
    ids=[]
    for acc,title in [('GSE72267','Development'),('GSE6613','External')]:
        sub=cat[cat.accession==acc]
        if sub.empty: st.info(f'Save {acc} via Expression data explorer first.'); return
        names={r.dataset_id:f'{r.accession} · {r.filename} · version {r.dataset_id}' for r in sub.itertuples()}
        ids.append(st.selectbox(title+' dataset',list(names),format_func=names.get,key='transfer_'+acc))
    key=tuple(ids)
    if st.button('Load both cohorts'):
        st.session_state.pop('transfer_loaded',None); st.session_state.pop('transfer_result',None)
        try:
            with st.spinner('Reading both stored matrices…'):
                st.session_state.transfer_loaded=(key,[load_dataset(i) for i in ids])
        except Exception as e: st.error(str(e))
    loaded=st.session_state.get('transfer_loaded')
    if not loaded or loaded[0]!=key:return
    (ma,xa,pa),(mb,xb,pb)=loaded[1]
    try:
        for meta,expected in [(ma,'GPL571'),(mb,'GPL96')]:
            if 'platform_id' not in meta or set(meta.platform_id.dropna())!={expected} or meta.platform_id.isna().any():
                raise ValueError(f'Expected all sample platform IDs to be {expected}. Review source matrix.')
        if set(ma.index)&set(mb.index): raise ValueError('Overlapping GEO sample IDs.')
        st.subheader('Development labels: GSE72267')
        a,ya,la=labels_ui(ma,xa,'tr_a'+str(key))
        st.subheader('External labels: GSE6613')
        b,yb,lb=labels_ui(mb,xb,'tr_b'+str(key))
    except Exception as e: st.error(str(e)); return
    st.caption('Fixed settings: up to 100 highest-variance rank features, training-only standardisation, logistic regression C=1, seed 42, score >0.5. External labels are used for evaluation, never fitting. No threshold tuning.')
    confirmed=st.checkbox('I reviewed exact labels, excluded other neurological conditions, and acknowledge this is an exploratory sample-level transfer test; participant overlap is not verified.')
    if st.button('Run fixed transfer evaluation'):
        st.session_state.pop('transfer_result',None)
        try:
            if not confirmed: raise ValueError('Review and confirm labels first.')
            with st.spinner('Evaluating fixed rank-based model…'):
                cv,met,pred,features,panel,explanation=transfer(a,b,ya,yb,explain=True)
            audit={'run_utc':datetime.now(timezone.utc).isoformat(),'development':{'dataset_id':int(ids[0]),'source':pa,'labels':la,'included_sample_ids':ya.index.tolist()},'external':{'dataset_id':int(ids[1]),'source':pb,'labels':lb,'included_sample_ids':yb.index.tolist()},'shared_probe_ids':panel,'transform':'within-sample average ranks (rank-0.5)/N, unique common IDs only, no cross-cohort scaling','model':'TopVariance 100, StandardScaler, logistic regression C=1, seed 42, threshold >0.5','versions':{'sklearn':sklearn.__version__,'scipy':scipy.__version__,'numpy':np.__version__},'limitations':'Exploratory transfer only; no gene mapping, participant verification, preprocessing equivalence, confounder adjustment or clinical validation. Development CV uses shared identifier availability, not target measurements.'}
            st.session_state.transfer_result= (key,cv,met,pred,features,audit,explanation)
        except Exception as e: st.error(f'Transfer failed: {e}')
    result=st.session_state.get('transfer_result')
    if not result or result[0]!=key or len(result)!=7:return
    _,cv,met,pred,features,audit,explanation=result
    if audit['development']['labels']!=la or audit['external']['labels']!=lb:
        st.info('Labels changed; rerun to show results.');return
    st.success(f"Evaluated fixed transfer model with {len(audit['shared_probe_ids']):,} shared unique probe IDs.")
    st.subheader('Development: five-fold cross-validation (rank-based model)')
    cols=['roc_auc','average_precision','accuracy','balanced_accuracy','sensitivity','specificity']
    st.dataframe(cv.groupby('model')[cols].mean().round(3),width='stretch')
    st.subheader('External: fixed test cohort (previously evaluated)')
    st.dataframe(met.round(3),hide_index=True,width='stretch')
    frames=[]
    for name,p in pred.groupby('model'):
        f,t,_=roc_curve(p.actual,p.score);frames.append(pd.DataFrame({'FPR':f,'TPR':t,'model':name}))
    st.plotly_chart(px.line(pd.concat(frames),x='FPR',y='TPR',color='model'),width='stretch')
    st.caption('No tuning against external results. Any subsequent changes motivated by these results require a new untouched cohort for confirmatory evaluation.')
    with st.expander('Selected probes and audit'):
        st.dataframe(features,width='stretch');st.json({**audit,'shared_probe_ids':f"{len(audit['shared_probe_ids'])} IDs (full list in download)"})
    for label,frame,name in [('Development fold metrics',cv,'transfer_cv'),('External metrics',met,'transfer_metrics'),('External predictions',pred,'transfer_predictions'),('Selected probes',features,'transfer_features')]:
        st.download_button('Export '+label,frame.to_csv(index=False),name+'.csv','text/csv')
    st.download_button('Export full audit',json.dumps(audit,indent=2,ensure_ascii=False),'transfer_audit.json','application/json')

    render_explanations(explanation,pred,met,audit)
