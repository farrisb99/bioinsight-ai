import json
from bioinsight import __version__
import streamlit as st
import pandas as pd
from bioinsight.core import COHORTS
from bioinsight.literature import search_literature
from bioinsight.geo import fetch_series
from bioinsight.matrix_ui import render as render_matrix
from bioinsight.storage_ui import render as render_storage
from bioinsight.analytics_ui import render as render_analytics
from bioinsight.ml_ui import render as render_ml
from bioinsight.transfer_ui import render as render_transfer
from bioinsight.rag_ui import render as render_rag
from bioinsight.workflow_ui import render as render_workflow
from bioinsight.review_team_ui import render as render_review_team
from bioinsight.knowledge_ui import render as render_knowledge
from bioinsight.studio_ui import render_evaluation, render_tracking, render_copilot
from bioinsight.guided_ui import render as render_guide_example
from bioinsight.home_ui import choose_tool, guide, home
from bioinsight.interface import keep_preference, styles

st.set_page_config(page_title="BioInsight AI", page_icon="🧬", layout="wide")
styles()
PAGES = {
    "Start here": "start",
    "Guided example": "example",
    "Ask about evidence": "evidence",
    "Saved research": "research",
    "Test the AI": "test",
    "Saved runs": "runs",
    "Advanced tools": "advanced",
    "Help & glossary": "help",
}


def change_page():
    st.query_params["view"] = PAGES[st.session_state["navigation"]]


def navigate(target, use_saved=False):
    if use_saved:
        st.session_state["ux_evidence_source"] = "Saved public abstracts"
        keep_preference("ux_evidence_source")
    st.session_state["navigation"] = target
    change_page()


if "navigation" not in st.session_state:
    st.session_state["navigation"] = next((label for label, slug in PAGES.items()
                                           if slug == st.query_params.get("view")), "Start here")
st.sidebar.title("BioInsight AI")
st.sidebar.caption(f"RESEARCH WORKSPACE · v{__version__}")
section = st.sidebar.radio("Navigation", list(PAGES), key="navigation", on_change=change_page)
st.sidebar.divider()
st.sidebar.caption("Public or simulated data only. Not for clinical use.")
page = choose_tool() if section == "Advanced tools" else section
if page == "Start here":
    home(navigate)
elif page == "Help & glossary":
    guide(navigate)
elif page == "Guided example":
    render_guide_example(navigate=navigate)
elif page == "Ask about evidence":
    render_copilot(navigate=navigate)
elif page == "Saved research":
    render_knowledge(navigate=navigate)
elif page == "Test the AI":
    render_evaluation(navigate=navigate)
elif page == "Saved runs":
    render_tracking(navigate=navigate)
elif page == 'Cohort registry':
    st.header('Candidate public cohorts')
    st.dataframe(pd.DataFrame(COHORTS), hide_index=True, column_config={'source':st.column_config.LinkColumn('Source')}, width="stretch")
    st.caption('Eligibility, sample labels, exclusions, platform mapping and preprocessing must be independently checked before modelling.')
elif page == 'Scientific data explorer':
    st.header('Scientific data explorer')
    st.write('Retrieve public study-level metadata from NCBI GEO. No expression measurements are imported here.')
    with st.form('geo_retrieval'):
        accession = st.text_input('GEO Series accession', 'GSE72267')
        submitted = st.form_submit_button('Retrieve study metadata')
    if submitted:
        st.session_state.pop('geo_record', None)
        try:
            with st.spinner('Retrieving study metadata from NCBI…'):
                st.session_state['geo_record'] = fetch_series(accession)
        except Exception as exc:
            st.error(f'Metadata retrieval failed: {exc}')
    record = st.session_state.get('geo_record')
    if record:
        fields = record['fields']
        st.success(f"Retrieved {record['accession']}")
        st.subheader(fields['title'][0])
        st.link_button('Open NCBI study record', f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={record['accession']}")
        c1, c2, c3 = st.columns(3)
        sample_ids = set(fields.get('sample_id', []))
        c1.metric('Listed sample IDs', len(sample_ids) if sample_ids else 'Not returned')
        c2.metric('Platforms', len(set(fields['platform_id'])) if fields.get('platform_id') else 'Not returned')
        c3.metric('PubMed IDs', len(set(fields['pubmed_id'])) if fields.get('pubmed_id') else 'Not returned')
        st.caption('Listed sample IDs are not a count of eligible participants. Metadata are submitted by the original investigators.')
        for key, label in [('summary', 'Study summary'), ('overall_design', 'Study design'), ('platform_id', 'Platform IDs'), ('pubmed_id', 'PubMed IDs'), ('status', 'Publication status'), ('last_update_date', 'Last updated')]:
            st.markdown(f'**{label}**')
            for value in fields.get(key, ['Not returned']):
                st.text(value)
        with st.expander('All structured metadata'):
            st.dataframe(pd.DataFrame([{'Field': k, 'Value': v} for k, values in fields.items() for v in values]), hide_index=True, width='stretch')
        with st.expander('Data provenance and original response'):
            st.json({k: v for k, v in record.items() if k not in ('fields', 'raw_text')})
            st.code(record['raw_text'], language=None)
        st.download_button('Export structured metadata (JSON)', json.dumps({k: v for k, v in record.items() if k != 'raw_text'}, ensure_ascii=False, indent=2), f"{record['accession']}_metadata.json", 'application/json')
        st.download_button('Export decoded SOFT text', record['raw_text'], f"{record['accession']}_metadata.txt", 'text/plain')
        st.info('Next: inspect sample phenotypes, exclusions and preprocessing before any real model training.')
elif page == 'Expression data explorer':
    render_matrix()
elif page == 'Scientific database':
    render_storage()
elif page == 'Scientific analytics studio':
    render_analytics()
elif page == 'Machine learning studio':
    render_ml()
elif page == 'Cross-study transfer lab':
    render_transfer()
elif page == 'Scientific AI research assistant':
    render_rag()
elif page == 'Scientific research workflow lab':
    render_workflow()
elif page == 'Scientific agent review lab':
    render_review_team()
elif page == 'Literature explorer':
    st.header('Europe PMC literature search')
    query = st.text_input('Search query', 'Parkinson AND blood AND transcriptomics AND biomarker')
    if st.button('Search public literature'):
        try:
            results = search_literature(query)
            st.session_state['papers'] = results
        except Exception as exc:
            st.session_state.pop('papers',None)
            st.error(f'Literature API unavailable or query failed: {exc}')
    if 'papers' in st.session_state:
        for paper in st.session_state['papers']:
            with st.expander(f"{paper['year']} | {paper['title']}"):
                if paper['url']:
                    st.link_button('Open source record', paper['url'])
                st.write(paper['abstract'] or 'No abstract returned.')
        if not st.session_state['papers']:
            st.info('No results returned.')
