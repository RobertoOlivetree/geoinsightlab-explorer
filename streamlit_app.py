import streamlit as st

st.set_page_config(
    page_title="GEOInsightLab",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "GEOInsightLab": [
        st.Page("pages/01_Home.py", title="Home", icon="🏠", default=True),
        st.Page("pages/02_Data_Exploration.py", title="Data Exploration", icon="🗺️"),
    ],
    "Spatial analysis": [
        st.Page("pages/03_Spatial_Clustering.py", title="Spatial Clustering", icon="📊"),
        st.Page("pages/04_Explainable_AI.py", title="Explainable AI", icon="🤖"),
        st.Page("pages/05_15_Minute_City.py", title="15-Minute City", icon="🚶"),
        st.Page("pages/06_Supervised_Learning.py", title="Supervised Learning", icon="📈"),
        st.Page("pages/07_Urban_Attractiveness.py", title="Urban Attractiveness", icon="🌆"),
        st.Page("pages/08_Spatial_Diagnostics.py", title="Spatial Diagnostics", icon="🧭"),
    ],
    "Project": [
        st.Page("pages/09_Methodology.py", title="Methodology", icon="🧪"),
        st.Page("pages/10_About.py", title="About", icon="ℹ️"),
    ],
}

page = st.navigation(pages, position="sidebar", expanded=True)
page.run()
