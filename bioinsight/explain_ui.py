"""Model debugging visualisations for the fixed exploratory transfer test."""
import json
import numpy as np
import plotly.express as px
import streamlit as st


def render_explanations(explanation,pred,met,audit):
    st.divider()
    st.header('Explainable AI — model debugging')
    st.warning('These attributions explain the behaviour of an exploratory, potentially unreliable model, not the biology of Parkinson’s disease. Do not interpret influential probes as validated biomarkers or use these outputs for clinical decisions.')
    auc=float(met.loc[met.model=='Logistic regression','roc_auc'].iloc[0])
    if auc<=0.5:
        st.warning(f'External ROC-AUC {auc:.3f}: no demonstrated reliable discrimination. Explanation is for failure investigation only.')
    st.caption('Exact interventional linear SHAP in selected, standardised rank-feature space. Development-only background; log-odds units. Correlations and rank constraints are not modelled. Implemented analytically in NumPy, not the SHAP package.')
    g=explanation['summary'].sort_values('mean_abs_shap',ascending=False)
    v=explanation['values']; scores=explanation['scores'].set_index('sample_id')
    ext=pred[pred.model=='Logistic regression'].set_index('sample_id')
    tabs=st.tabs(['Global importance','Sample explanation','Attribution shift','Explanation audit'])
    with tabs[0]:
        st.plotly_chart(px.bar(g.head(20).sort_values('mean_abs_shap'),x='mean_abs_shap',y='feature_id',orientation='h',labels={'mean_abs_shap':'Mean absolute SHAP (log-odds)','feature_id':'Probe ID'}),width='stretch')
        st.dataframe(g,width='stretch',hide_index=True)
        st.caption('Importance summarises model reliance across the external cohort, not predictive utility, statistical significance or causality.')
    with tabs[1]:
        sid=st.selectbox('External sample to inspect',v.index.tolist(),key='explain_sample')
        row=ext.loc[sid]; sc=scores.loc[sid]
        cols=st.columns(4)
        cols[0].metric('Submitted label','PD' if row.actual==1 else 'Healthy')
        cols[1].metric('Model class','PD' if row.predicted==1 else 'Healthy')
        cols[2].metric('Model score',f'{row.score:.3f}')
        cols[3].metric('Reconstructed log-odds',f'{sc.model_log_odds:.3f}')
        s=v.loc[sid]; top=s.abs().sort_values(ascending=False).head(15).index
        f=s.loc[top].rename('contribution').rename_axis('feature_id').reset_index()
        f['direction']=np.where(f.contribution>=0,'Toward PD class','Toward healthy class')
        st.plotly_chart(px.bar(f.iloc[::-1],x='contribution',y='feature_id',color='direction',orientation='h',labels={'contribution':'SHAP contribution (log-odds)'}),width='stretch')
        st.write(f"Base log-odds {sc.base_log_odds:.4f} + displayed contributions {s.loc[top].sum():.4f} + remaining contributions {s.drop(top).sum():.4f} = {sc.model_log_odds:.4f} (rounding may apply).")
        st.caption('A positive contribution increases the model log-odds for class 1 relative to the development background. Model scores are not calibrated clinical risks.')
    with tabs[2]:
        st.plotly_chart(px.scatter(g,x='development_mean_abs_shap',y='mean_abs_shap',hover_name='feature_id',color='mean_standardised_rank_shift',labels={'development_mean_abs_shap':'Development mean |SHAP|','mean_abs_shap':'External mean |SHAP|','mean_standardised_rank_shift':'Mean standardised rank shift'}),width='stretch')
        st.caption('Differences in attribution magnitudes or signed feature shifts can motivate investigation, but do not establish batch effects or their causes. No adjustment or retraining is performed.')
    with tabs[3]:
        record={'transfer_audit':audit,'method':'Exact interventional linear SHAP: beta*(z-mean_train_z), selected standardised rank features, log-odds output', 'background':'Full development training cohort only', 'base_log_odds':explanation['base'],'max_absolute_additivity_error':explanation['max_error'],'external_roc_auc':auc,'limitations':'Not correlation-aware; not causal; no biomarker validation; external cohort already evaluated; no tuning.'}
        st.json({k:v for k,v in record.items() if k!='transfer_audit'})
        st.download_button('Export explanation audit',json.dumps(record,indent=2,ensure_ascii=False),'explanation_audit.json','application/json')
    st.download_button('Export global attributions',g.to_csv(index=False),'global_shap.csv','text/csv')
    st.download_button('Export all sample attributions',v.to_csv(),'sample_shap.csv','text/csv')
    st.download_button('Export reconstruction checks',scores.to_csv(),'shap_reconstruction.csv','text/csv')
