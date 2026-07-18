import streamlit as st
from utils.theme import apply_theme

apply_theme()

st.markdown(
    """
    <div class="hero">
      <h1>🌍 GEOInsightLab</h1>
      <h3>Data Science for Spatial Literacy</h3>
      <p>
        Interactive scientific platform associated with the doctoral thesis
        <em>Data Science in Spatial Literacy</em>.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "The application integrates exploratory spatial analysis, clustering, "
    "explainable artificial intelligence, accessibility, supervised learning, "
    "urban attractiveness and spatial diagnostics for the Porto case study."
)

st.subheader("Dataset currently connected")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Buildings", "31,873")
c2.metric("Variables", "27")
c3.metric("Study area", "Porto")
c4.metric("Spatial unit", "Building")

st.subheader("Scientific workflow")
st.code(
    "Data → Exploration → Clustering → Explainable AI → 15-Minute City "
    "→ Supervised Learning → Urban Attractiveness → Spatial Diagnostics",
    language=None,
)

cards = [
    ("🗺️", "Data Exploration", "Explore the building database and service-accessibility indicators."),
    ("📊", "Spatial Clustering", "Inspect validated cluster solutions and compare their profiles."),
    ("🤖", "Explainable AI", "Explain cluster assignments with Decision Tree and Random Forest models."),
    ("🚶", "15-Minute City", "Analyse access to health, retail, postal, banking and green services."),
    ("📈", "Supervised Learning", "Evaluate predictive models using transparent validation metrics."),
    ("🌆", "Urban Attractiveness", "Reconstruct the PCA-based analytical workflow from available variables."),
    ("🧭", "Spatial Diagnostics", "Assess spatial structure using nearest-neighbour diagnostics."),
    ("🧪", "Methodology", "Review traceability between the application and the thesis."),
]
cols = st.columns(4)
for i, (icon, title, text) in enumerate(cards):
    with cols[i % 4]:
        st.markdown(
            f'<div class="card"><h3>{icon} {title}</h3><p>{text}</p></div>',
            unsafe_allow_html=True,
        )

st.divider()
st.caption("Roberto de Oliveira Machado · NOVA FCSH / CICS.NOVA")
