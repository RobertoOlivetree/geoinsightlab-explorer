import streamlit as st
import pandas as pd
from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, NUMERIC_COLUMNS
from utils.charts import correlation_heatmap, histogram

configure_page("Spatial Statistics", "📊")
page_intro("Spatial Statistics", "Inspect distributions, relationships and global spatial autocorrelation.")
df=load_data(); parishes=parish_filter(df,"stats_parishes"); view=filter_data(df,parishes)
selected=st.multiselect("Variables",NUMERIC_COLUMNS,default=["numero_servicos_proximos","distancia_media_servicos","pop_total","pop_64_mais"])
if len(selected)>=2:
    st.plotly_chart(correlation_heatmap(view,selected),use_container_width=True)
else:
    st.warning("Select at least two variables.")

variable=st.selectbox("Distribution",NUMERIC_COLUMNS)
st.plotly_chart(histogram(view,variable),use_container_width=True)

st.markdown("### Global Moran's I")
st.caption("Calculated from a k-nearest-neighbour spatial weights matrix on a reproducible sample when the dataset is large.")
k=st.slider("Neighbours (k)",4,24,8)
if st.button("Calculate Moran's I"):
    try:
        from libpysal.weights import KNN
        from esda.moran import Moran
        sample=view.dropna(subset=["longitude","latitude",variable])
        if len(sample)>8000: sample=sample.sample(8000,random_state=42)
        w=KNN.from_array(sample[["longitude","latitude"]].to_numpy(),k=k); w.transform="R"
        moran=Moran(sample[variable].to_numpy(),w,permutations=999)
        a,b,c=st.columns(3); a.metric("Moran's I",f"{moran.I:.4f}"); b.metric("Expected I",f"{moran.EI:.4f}"); c.metric("Permutation p",f"{moran.p_sim:.4f}")
    except Exception as exc:
        st.error(f"Moran's I could not be calculated: {exc}")
