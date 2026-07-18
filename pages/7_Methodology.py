import streamlit as st
from utils.ui import configure_page, page_intro
configure_page("Methodology", "📚")
page_intro("Methodology", "How the interactive modules correspond to the doctoral research workflow.")
st.markdown("""
### Data exploration
The platform begins with building-level observations and associated population, service-count, distance and parish attributes.

### Unsupervised learning
Three clustering solutions are supplied with the dataset: K-Means, Gaussian Mixture Model and Agglomerative Clustering. Users can inspect the stored solutions or recompute models on selected variables.

### Urban attractiveness
The interactive index standardises selected service-access variables and extracts the first principal component. Mean service distance is treated as a cost variable, so shorter distances increase the index. The score is rescaled to the interval 0–1 and divided into quintile classes.

### Explainable AI
Decision Tree and Random Forest models are trained as explanatory surrogate models for the cluster labels. Global feature importance and local SHAP contributions reveal which variables support each prediction.

### Spatial statistics
The statistics module provides correlations, distributions and Global Moran's I based on a k-nearest-neighbour weights matrix.

### Reproducibility
Random seeds are fixed at 42. Large operations use reproducible samples to remain viable in Streamlit Community Cloud.
""")
st.warning("The web interface operationalises the thesis workflow; it is not a substitute for the complete methodological descriptions and validation reported in the thesis.")
