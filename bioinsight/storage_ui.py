"""Database workspace and SQL learning examples."""
import json
import streamlit as st
from bioinsight.storage import (DB_NAME, MAX_SAVED_CELLS, save_record, query, CATALOG, FIELDS, COUNTS, GROUPS, FEATURE, PROVENANCE)


def save_control(record):
    st.subheader('Save this matrix to the local scientific database')
    st.caption('Stores submitted values, sample annotations and provenance; duplicates of the same file are not imported twice. Public GEO data only.')
    if record['expression'].size > MAX_SAVED_CELLS:
        st.info('Matrix exceeds the current 5 million measurement storage limit.')
        return
    if st.button('Save dataset to database'):
        try:
            with st.spinner('Writing measurements and metadata to SQLite…'):
                did, created = save_record(record)
            st.success(f'Dataset {did} saved.' if created else f'This file is already stored as dataset {did}.')
        except Exception as exc:
            st.error(f'Database save failed: {exc}')


def render():
    st.header('Scientific database')
    st.write('Inspect locally saved public GEO matrices and run reproducible SQL query templates. Data persist after restarting BioInsight AI.')
    st.caption(f'Local SQLite database: {DB_NAME}')
    st.caption('Each file version remains separate. No automatic diagnosis assignment, feature mapping or cohort merging.')
    try:
        catalog = query(CATALOG)
        if catalog.empty:
            st.info('Load a matrix in Expression data explorer, then click Save dataset to database.')
            return
        st.dataframe(catalog, hide_index=True, width='stretch')
        names = {row.dataset_id: f'{row.accession} · {row.filename} · version {row.dataset_id}' for row in catalog.itertuples()}
        did = st.selectbox('Stored dataset', list(names), format_func=names.get)
        mode = st.radio('SQL query', ['Measurement integrity', 'Sample annotation counts', 'Expression for a feature'])
        if mode == 'Measurement integrity':
            sql, params = COUNTS, (did,)
        elif mode == 'Sample annotation counts':
            fields = query(FIELDS,(did,))['field'].tolist()
            if not fields:
                st.info('No annotations stored.'); return
            default = next((i for i,f in enumerate(fields) if f.startswith('characteristics_ch1')),0)
            field = st.selectbox('Metadata field', fields, index=default)
            sql, params = GROUPS, (did,field)
        else:
            feature = st.text_input('Exact feature / probe ID')
            if not feature.strip():
                st.info('Copy an ID from the Expression preview tab.'); return
            sql, params = FEATURE, (did,feature.strip())
        st.code(sql, language='sql')
        st.write('Bound parameters:', list(params))
        result = query(sql, params)
        st.dataframe(result, hide_index=True, width='stretch')
        st.download_button('Export query results CSV', result.to_csv(index=False), 'query_results.csv', 'text/csv')
        with st.expander('Stored source provenance'):
            st.json(json.loads(query(PROVENANCE,(did,)).iloc[0,0]))
    except Exception as exc:
        st.error(f'Database query failed: {exc}')
