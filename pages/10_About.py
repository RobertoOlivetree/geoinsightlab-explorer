import streamlit as st
from utils.theme import apply_theme, header

apply_theme()
header("About", "Project authorship and scientific context.")

st.markdown(
    """
    **Project:** GEOInsightLab  
    **Subtitle:** Data Science for Spatial Literacy  
    **Author:** Roberto de Oliveira Machado  
    **Institutional context:** NOVA FCSH / CICS.NOVA  
    **Study area:** Porto, Portugal
    """
)

st.subheader("Purpose")
st.write(
    "GEOInsightLab integrates spatial-data exploration, machine learning, "
    "explainable artificial intelligence and spatial diagnostics in a single "
    "interactive environment designed to support spatial literacy."
)

st.subheader("Current release")
st.write(
    "This release connects the real Porto building dataset and provides "
    "functional modules wherever the available fields support reproducible "
    "analysis. Modules requiring unavailable final model artefacts are explicitly "
    "labelled as exploratory reconstructions."
)
