import streamlit as st
import plotly.express as px
from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, SERVICE_COLUMNS
from utils.analysis import attractiveness_index
from utils.charts import point_map, scree_plot

configure_page("Urban Attractiveness", "⭐")
page_intro("Urban Attractiveness", "Construct a transparent PCA-based index from the service-access variables used in the case study.")
df=load_data(); parishes=parish_filter(df,"attr_parishes"); view=filter_data(df,parishes)
features=st.multiselect("Index variables",["numero_servicos_proximos","distancia_media_servicos",*SERVICE_COLUMNS],default=["numero_servicos_proximos","distancia_media_servicos",*SERVICE_COLUMNS])
if len(features)<2: st.warning("Select at least two variables.")
else:
    result,pca,loadings=attractiveness_index(view,features)
    c1,c2,c3=st.columns(3); c1.metric("PC1 explained variance",f"{pca.explained_variance_ratio_[0]*100:.2f}%"); c2.metric("Mean index",f"{result['attractiveness_index'].mean():.3f}"); c3.metric("Very high class",f"{(result['attractiveness_class'].astype(str)=='Very high').sum():,}")
    st.plotly_chart(point_map(result,"attractiveness_index"),use_container_width=True)
    left,right=st.columns(2)
    left.plotly_chart(scree_plot(pca.explained_variance_ratio_),use_container_width=True)
    right.plotly_chart(px.bar(loadings.sort_values("PC1 loading"),x="PC1 loading",y="Variable",orientation="h",height=420),use_container_width=True)
    st.plotly_chart(px.histogram(result,x="attractiveness_index",color="attractiveness_class",nbins=50,height=430),use_container_width=True)
    st.download_button("Download index",result.drop(columns=["geometry_wkt"],errors="ignore").to_csv(index=False).encode("utf-8"),"urban_attractiveness.csv","text/csv")
