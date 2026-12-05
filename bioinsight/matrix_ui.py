"""Streamlit views for independent cohort inspection."""
import json
import plotly.express as px
import streamlit as st
from bioinsight.geo import validate_accession
from bioinsight.storage_ui import save_control
from bioinsight.matrix import discover_matrices, fetch_matrix, audit_matrix, matrix_record, matrix_directory, MAX_COMPRESSED


def render():
    st.header('Expression data explorer')
    st.write('Download a public GEO Series Matrix and inspect submitted expression measurements and sample annotations before modelling.')
    st.caption('One matrix at a time. No automatic phenotype assignment, normalisation or cross-platform merging. Feature IDs may be probes rather than genes.')
    method = st.radio('Data retrieval method', ['Automatic / direct download', 'Upload a GEO matrix file'], horizontal=True)
    with st.form('matrix_search'):
        accession = st.text_input('GEO Series accession', 'GSE72267')
        submitted = st.form_submit_button('Find expression files' if method.startswith('Automatic') else 'Set study accession')
    if submitted:
        st.session_state.pop('matrix_files', None)
        st.session_state.pop('matrix_record', None)
        try:
            acc = validate_accession(accession)
            if method.startswith('Automatic'):
                with st.spinner('Checking NCBI…'):
                    files, reason = discover_matrices(acc)
            else:
                files, reason = [], None
            st.session_state['matrix_files'] = (acc, files, reason, method)
        except Exception as exc:
            st.error(f'File discovery failed: {exc}')
    found = st.session_state.get('matrix_files')
    if not found or found[3] != method:
        return
    acc, files, reason, _ = found
    st.link_button('Open NCBI study', f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}')
    if method.startswith('Automatic'):
        if reason:
            st.warning(f'{reason} Showing possible GEO filenames, not confirmed available. Try the direct download or switch to file upload.')
        filename = st.selectbox(f'Matrix filenames for {acc}', files, key=f'matrix_select_{acc}')
        st.link_button('Open direct file link in browser', matrix_directory(acc) + filename)
        if st.button('Download and inspect expression data'):
            st.session_state.pop('matrix_record', None)
            try:
                with st.spinner('Downloading and checking the matrix…'):
                    record = fetch_matrix(acc, filename)
                    record['audit'] = audit_matrix(record['expression'])
                st.session_state['matrix_record'] = record
            except Exception as exc:
                st.error(f'Matrix ingestion failed: {exc}. Try another candidate or use file upload if you can download the file separately.')
    else:
        st.caption('Download the Series Matrix .txt.gz from the public GEO study page. Keep it compressed and retain the original filename. Local uploads are identified separately in provenance.')
        uploaded = st.file_uploader('GEO Series Matrix (.txt.gz)', type=['gz'], key=f'matrix_upload_{acc}')
        if uploaded is None:
            return
        filename = uploaded.name
        if st.button('Inspect uploaded expression data'):
            st.session_state.pop('matrix_record', None)
            try:
                if uploaded.size > MAX_COMPRESSED:
                    raise ValueError('Compressed file exceeds the 100 MiB safety limit.')
                with st.spinner('Checking the uploaded matrix…'):
                    record = matrix_record(uploaded.getvalue(), acc, filename)
                    record['audit'] = audit_matrix(record['expression'])
                st.session_state['matrix_record'] = record
            except Exception as exc:
                st.error(f'Matrix ingestion failed: {exc}')
    record = st.session_state.get('matrix_record')
    if not record or record['provenance']['filename'] != filename or record['provenance']['accession'] != acc:
        return
    samples, expression, audit = record['samples'], record['expression'], record['audit']
    st.success(f'Loaded {filename}')
    a,b,c,d = st.columns(4)
    a.metric('Samples', f"{audit['samples']:,}")
    b.metric('Features / probes', f"{audit['features']:,}")
    c.metric('Missing measurements', f"{audit['missing_values']:,}")
    d.metric('Rows with duplicate feature IDs', f"{audit['duplicate_feature_rows']:,}")
    st.caption('Sample IDs are not necessarily unique participants. Duplicate feature rows are preserved, not merged.')
    if audit['duplicate_feature_rows'] or audit['all_missing_features']:
        st.warning(f"Review duplicate feature IDs and {audit['all_missing_features']} entirely missing feature rows before modelling.")
    tab1,tab2,tab3,tab4 = st.tabs(['Sample metadata','Expression preview','Data quality','Provenance'])
    with tab1:
        st.dataframe(samples.reset_index(), hide_index=True, width='stretch')
        if len(samples.columns):
            options = list(samples.columns)
            default = next((i for i,k in enumerate(options) if k.startswith('characteristics_ch1')),0)
            field = st.selectbox('Explore an annotation field', options, index=default)
            counts = samples[field].replace('', '(empty)').value_counts(dropna=False).rename_axis('Annotation').reset_index(name='Samples')
            st.dataframe(counts, hide_index=True, width='stretch')
        st.download_button('Export sample metadata CSV', samples.to_csv(), f'{acc}_samples.csv','text/csv')
    with tab2:
        st.caption('First 30 feature rows and 12 sample columns, using values as submitted by the study.')
        st.dataframe(expression.iloc[:30,:12], width='stretch')
        st.download_button('Export expression preview CSV', expression.iloc[:30,:12].to_csv(), f'{acc}_expression_preview.csv','text/csv')
    with tab3:
        st.dataframe(audit['per_sample'], hide_index=True, width='stretch')
        st.plotly_chart(px.histogram(audit['per_sample'], x='median_expression', title='Distribution of per-sample medians'), width='stretch')
        st.caption('Descriptive check only. The expression scale and preprocessing must be confirmed from the study; this plot cannot establish normalisation or batch effects.')
        st.download_button('Export sample quality audit CSV', audit['per_sample'].to_csv(index=False), f'{acc}_quality.csv','text/csv')
    with tab4:
        st.json(record['provenance'])
        st.download_button('Export provenance JSON', json.dumps(record['provenance'], indent=2), f'{acc}_provenance.json','application/json')
    save_control(record)
    if st.button('Release loaded matrix from memory'):
        st.session_state.pop('matrix_record', None)
        st.rerun()
