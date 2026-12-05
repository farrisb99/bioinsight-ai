"""Streamlit workspace for exploratory single-cohort statistics."""
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from bioinsight.storage import query, CATALOG
from bioinsight.analytics import load_dataset, select_groups, pca_analysis, compare_groups


def render():
    st.header('Scientific analytics studio')
    st.warning('Exploratory research only. These analyses use submitted expression values, not clinical predictions. Check participant independence, preprocessing, batch effects, and confounders before interpreting results.')
    catalog = query(CATALOG)
    if catalog.empty:
        st.info('Save a public GEO matrix in Expression data explorer first.')
        return
    names = {r.dataset_id:f'{r.accession} · {r.filename} · version {r.dataset_id}' for r in catalog.itertuples()}
    did = st.selectbox('Stored cohort', list(names),format_func=names.get)
    if st.button('Load cohort for analysis'):
        st.session_state.pop('analytics_loaded',None)
        try:
            with st.spinner('Reconstructing expression matrix from SQLite…'):
                st.session_state.analytics_loaded = (did,load_dataset(did))
        except Exception as exc:
            st.error(f'Cannot load cohort: {exc}')
    loaded = st.session_state.get('analytics_loaded')
    if not loaded or loaded[0]!=did:
        return
    metadata, expression, provenance = loaded[1]
    st.success(f'Loaded {len(metadata)} samples and {len(expression):,} feature rows.')
    fields = [f for f in metadata.columns if 2<=metadata[f].replace('',None).nunique()<=50]
    if not fields:
        st.info('No annotation field with 2–50 distinct values.'); return
    default = next((i for i,f in enumerate(fields) if metadata[f].fillna('').str.lower().str.startswith('diagnosis:').any()),0)
    field = st.selectbox('Grouping annotation (verify against study documentation)',fields,index=default,key=f'anafield{did}')
    counts = metadata[field].value_counts(dropna=False).rename_axis('annotation').reset_index(name='samples')
    st.dataframe(counts,hide_index=True,width='stretch')
    values = sorted(v for v in metadata[field].dropna().unique() if str(v).strip())
    if len(values)<2: return
    with st.form(f'analysis_form_{did}_{field}'):
        a = st.selectbox('Group A / reference',values)
        b = st.selectbox('Group B / comparison',values,index=1)
        top = st.selectbox('Maximum features for PCA (highest variance)',[100,500,1000],index=1)
        scale = st.checkbox('Standardise each feature for PCA',value=False)
        confirmed = st.checkbox('I reviewed the grouping values; these are submitted sample labels, not verified independent participants.')
        run = st.form_submit_button('Run exploratory analysis')
    if run:
        st.session_state.pop('analytics_results',None)
        try:
            if not confirmed: raise ValueError('Review and confirm the grouping first.')
            selected, labels = select_groups(metadata,expression,field,a,b)
            with st.spinner('Running PCA and Welch tests…'):
                scores, ratios, ids = pca_analysis(selected,top,scale)
                results = compare_groups(selected,labels,a,b)
            manifest = {'dataset_id':int(did),'source':provenance,'run_utc':datetime.now(timezone.utc).isoformat(),'group_field':field,'group_a':a,'group_b':b,'sample_ids_a':labels[labels==a].index.tolist(),'sample_ids_b':labels[labels==b].index.tolist(),'excluded_sample_ids':metadata.index[~metadata.index.isin(labels.index)].tolist(),'pca_max_features':top,'pca_feature_rows':ids.tolist(),'pca_standardised':scale,'test':'two-sided Welch t-test; complete rows with nonzero within-group variance; BH across finite tested p-values; unadjusted for covariates','effect':'mean B minus mean A in submitted expression units; no assumed log scale','limitations':'exploratory, independence and confounding not established; no clinical use'}
            st.session_state.analytics_results = (did,field,scores,ratios,results,manifest)
        except Exception as exc:
            st.error(f'Analysis failed: {exc}')
    saved = st.session_state.get('analytics_results')
    if not saved or saved[:2]!=(did,field): return
    _,_,scores,ratios,results,m = saved
    a,b=m['group_a'],m['group_b']
    ids=m['sample_ids_a']+m['sample_ids_b']
    labels=metadata.loc[ids,field]
    st.caption(f'Last completed run: {a} (n={len(m["sample_ids_a"])}) vs {b} (n={len(m["sample_ids_b"])}) | Excluded: {len(m["excluded_sample_ids"])}. Change settings and rerun to update.')
    good = results[results.status=='tested'].copy()
    c1,c2,c3 = st.columns(3)
    c1.metric('Tested feature rows',f'{len(good):,}')
    c2.metric('Excluded feature rows',f'{len(results)-len(good):,}')
    c3.metric('Exploratory FDR < 0.05',f'{(good.fdr_bh<.05).sum():,}')
    pca, diff, heat, audit = st.tabs(['PCA','Group comparison','Expression heatmap','Analysis audit'])
    with pca:
        frame=scores.assign(group=labels.reindex(scores.index)).reset_index()
        fig=px.scatter(frame,x='PC1',y='PC2',color='group',hover_name='sample_id',labels={'PC1':f'PC1 ({ratios[0]:.1%})','PC2':f'PC2 ({ratios[1]:.1%})'})
        st.plotly_chart(fig,width='stretch')
        st.caption(f'PCA uses {len(m["pca_feature_rows"])} complete variable rows; feature selection is unsupervised within this cohort. Separation is not evidence of predictive accuracy.')
        st.download_button('Export PCA scores',frame.to_csv(index=False),'pca_scores.csv','text/csv')
    with diff:
        st.caption('Effect is mean B − mean A in submitted units, NOT log fold change. Welch tests assume independent observations; FDR is exploratory and does not correct confounding.')
        if not good.empty:
            good['minus_log10_p']=-np.log10(good.p_value.clip(lower=np.finfo(float).tiny))
            good['FDR < 0.05']=good.fdr_bh<.05
            fig=px.scatter(good,x='mean_difference_b_minus_a',y='minus_log10_p',color='FDR < 0.05',hover_data=['feature_id','feature_no','fdr_bh'],labels={'mean_difference_b_minus_a':'Mean difference (B − A)','minus_log10_p':'−log10(raw p)'},render_mode='webgl')
            st.plotly_chart(fig,width='stretch')
            st.dataframe(good.sort_values('fdr_bh').head(100),hide_index=True,width='stretch')
            options=good.sort_values('fdr_bh').head(100).set_index('feature_no').feature_id.to_dict()
            f=st.selectbox('Inspect one of the top 100 tested feature rows',list(options),format_func=lambda i:f'{options[i]} (row {i})')
            st.plotly_chart(px.box(pd.DataFrame({'sample_id':ids,'group':labels.to_numpy(),'expression':expression.iloc[f].loc[ids].to_numpy()}),x='group',y='expression',points='all',hover_name='sample_id'),width='stretch')
        else: st.info('No eligible feature rows for testing.')
        st.download_button('Export all feature results',results.to_csv(index=False),'group_comparison.csv','text/csv')
    with heat:
        if not good.empty:
            rows=good.sort_values('fdr_bh').head(30).feature_no.to_numpy()
            x=expression.iloc[rows].loc[:,ids].to_numpy()
            z=(x-x.mean(axis=1,keepdims=True))/x.std(axis=1,keepdims=True)
            names=[f'{expression.index[r]} | row {r}' for r in rows]
            fig=px.imshow(z, x=[f'{s} | {labels[s]}' for s in ids],y=names,aspect='auto',color_continuous_scale='RdBu_r',color_continuous_midpoint=0,labels={'color':'row z-score'})
            st.plotly_chart(fig,width='stretch')
            st.caption('Top 30 rows ranked by FDR, selected using these same groups. Row standardisation is for display only; this supervised selection makes the heatmap unsuitable as independent validation.')
    with audit:
        st.dataframe(results.status.value_counts().rename_axis('status').reset_index(name='rows'),hide_index=True)
        st.json(m)
        st.download_button('Export analysis manifest',json.dumps(m,indent=2,ensure_ascii=False),'analysis_manifest.json','application/json')
