import streamlit as st
from utils.ui import configure_page
from utils.loaders import load_data

configure_page("Home")
df = load_data()

st.title("GEOInsightLab")
st.subheader("Spatial Data Science and Explainable Artificial Intelligence")
st.write(
    "GEOInsightLab is an interactive scientific platform that reproduces the analytical workflow "
    "developed in the doctoral research *Data Science in Spatial Literacy*. It combines spatial "
    "exploration, clustering, urban attractiveness, supervised learning and explainable AI."
)

c1,c2,c3,c4 = st.columns(4)
c1.metric("Buildings", f"{len(df):,}")
c2.metric("Parishes", df["designacao_simplificada"].nunique())
c3.metric("Services recorded", f"{int(df['numero_servicos_proximos'].sum()):,}")
c4.metric("Variables", len(df.columns))

st.markdown("### Scientific workflow")
st.markdown(
    "**1. Explore data → 2. Identify spatial patterns → 3. Compare clustering algorithms → "
    "4. Construct an attractiveness index → 5. Explain model predictions.**"
)

st.info("Use the page menu on the left to open each analytical module.")

st.markdown("### Data scope")
st.write(
    "The current release uses the Porto case-study dataset included in the repository. The platform "
    "does not introduce walking-speed scenarios or other variables outside the thesis workflow."
)
