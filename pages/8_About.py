import streamlit as st
from utils.ui import configure_page, page_intro
configure_page("About", "ℹ️")
page_intro("About GEOInsightLab", "An open research and teaching platform for spatial literacy.")
st.markdown("""
**GEOInsightLab** was developed by **Roberto de Oliveira Machado** as part of doctoral research on Data Science in Spatial Literacy at NOVA FCSH / CICS.NOVA.

The project demonstrates how spatial data science, machine learning and explainable artificial intelligence can support the interpretation of geographic phenomena.

### Citation
Machado, R. O. — *Data Science in Spatial Literacy*. Doctoral thesis, NOVA University Lisbon.

### Repository contents
- Streamlit application
- Porto case-study dataset
- Modular analysis utilities
- Reproducible installation specification
- Methodology and data documentation
""")
