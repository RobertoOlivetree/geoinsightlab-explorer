import streamlit as st
from utils.theme import apply_theme, header

apply_theme()
header(
    "Methodology",
    "Scientific traceability between GEOInsightLab, the thesis and the connected dataset.",
)

st.subheader("Implementation rule")
st.write(
    "A module is implemented only when its inputs can be traced to the thesis, "
    "the project notebooks or the validated Porto dataset. Interactive "
    "reconstructions are identified as such."
)

st.subheader("Connected data")
st.markdown(
    """
    The current Parquet dataset contains:

    - 31,873 building records;
    - building identifiers and types;
    - parish and BGRI attributes;
    - area and demographic variables;
    - seven service-accessibility categories;
    - total accessible services and mean service distance;
    - K-means, Gaussian Mixture and Agglomerative cluster assignments;
    - latitude, longitude and WKT building geometry.
    """
)

st.subheader("Application-to-thesis mapping")
st.dataframe(
    {
        "Module": [
            "Data Exploration",
            "Spatial Clustering",
            "Explainable AI",
            "15-Minute City",
            "Supervised Learning",
            "Urban Attractiveness",
            "Spatial Diagnostics",
        ],
        "Thesis alignment": [
            "Figures 33–39",
            "Figures 40–44",
            "Figures 45–48",
            "Figures 49–54",
            "Table 32 and associated modelling",
            "Figures 55–62",
            "Figures 63–65",
        ],
        "Current status": [
            "Functional",
            "Functional with stored clusters and interactive validation",
            "Functional surrogate explanation",
            "Functional from stored accessibility indicators",
            "Functional cluster-prediction validation",
            "Exploratory PCA reconstruction",
            "Exploratory nearest-neighbour diagnostic",
        ],
    },
    use_container_width=True,
)

st.subheader("Scientific workflow")
st.code(
    "Raw data\n"
    "↓\nPre-processing\n"
    "↓\nExploration\n"
    "↓\nClustering\n"
    "↓\nExplainable AI\n"
    "↓\nAccessibility\n"
    "↓\nSupervised learning\n"
    "↓\nUrban attractiveness\n"
    "↓\nSpatial diagnostics",
    language=None,
)
