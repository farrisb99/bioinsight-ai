"""Offline, read-only entry point for the hosted portfolio preview."""
import streamlit as st

from bioinsight.guided_ui import render
from bioinsight.interface import hero, styles

st.set_page_config(page_title="BioInsight AI | Portfolio preview", page_icon="🧬", layout="wide")
styles()
hero(preview=True)
render(preview=True)
