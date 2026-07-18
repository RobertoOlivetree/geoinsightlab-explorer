import streamlit as st
from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, SERVICE_COLUMNS, CLUSTER_COLUMNS
from utils.charts import point_map, cluster_profile
from utils.analysis import run_clustering

configure_page("Clustering", "🧩")
page_intro("Clustering Explorer", "Compare the stored thesis solutions or recompute K-Means, GMM and Agglomerative clustering on a reproducible sample.")
df=load_data(); parishes=parish_filter(df,"cluster_parishes"); view=filter_data(df,parishes)
features=st.multiselect("Features",["numero_servicos_proximos","distancia_media_servicos","pop_total","pop_64_mais",*SERVICE_COLUMNS],default=["numero_servicos_proximos","distancia_media_servicos",*SERVICE_COLUMNS])
mode=st.radio("Analysis mode",["Stored thesis clusters","Recompute clusters"],horizontal=True)
if mode=="Stored thesis clusters":
    alg=st.selectbox("Algorithm",list(CLUSTER_COLUMNS)); cluster_col=CLUSTER_COLUMNS[alg]
    mapped=view.copy(); mapped[cluster_col]=mapped[cluster_col].astype(str)
    st.plotly_chart(point_map(mapped,cluster_col),use_container_width=True)
    fig,profiles=cluster_profile(mapped,cluster_col,features)
    st.plotly_chart(fig,use_container_width=True); st.dataframe(profiles,use_container_width=True)
else:
    alg=st.selectbox("Algorithm",list(CLUSTER_COLUMNS)); n=st.slider("Number of clusters",2,8,3)
    if len(features)<2: st.warning("Select at least two features.")
    elif st.button("Run clustering",type="primary"):
        with st.spinner("Running model…"):
            result,score=run_clustering(view,features,alg,n)
        st.metric("Silhouette score",f"{score:.3f}")
        st.plotly_chart(point_map(result,"cluster_recomputed"),use_container_width=True)
        fig,profiles=cluster_profile(result,"cluster_recomputed",features)
        st.plotly_chart(fig,use_container_width=True); st.dataframe(profiles,use_container_width=True)
