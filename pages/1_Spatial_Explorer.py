import streamlit as st
from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, NUMERIC_COLUMNS
from utils.charts import point_map, histogram

configure_page("Spatial Explorer", "🗺️")
page_intro("Spatial Data Explorer", "Explore buildings, population, services, distance and the three stored cluster solutions.")
df = load_data()
parishes = parish_filter(df, "explorer_parishes")
view = filter_data(df, parishes)

variables = ["numero_servicos_proximos","distancia_media_servicos","pop_total","pop_64_mais","area","cluster_kmeans","cluster_gmm","cluster_agglo"]
variable = st.selectbox("Map variable", variables, format_func=lambda x: x.replace("_"," ").title())

c1,c2,c3,c4=st.columns(4)
c1.metric("Buildings",f"{len(view):,}")
c2.metric("Mean services",f"{view['numero_servicos_proximos'].mean():.2f}")
c3.metric("Mean distance",f"{view['distancia_media_servicos'].mean():.1f} m")
c4.metric("Population 65+",f"{int(view['pop_64_mais'].sum()):,}")

st.plotly_chart(point_map(view, variable), use_container_width=True)
if variable in NUMERIC_COLUMNS:
    st.plotly_chart(histogram(view, variable), use_container_width=True)

with st.expander("Data table"):
    cols=["osm_id","designacao_simplificada",variable,"latitude","longitude"]
    st.dataframe(view[[c for c in cols if c in view.columns]], use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV", view.to_csv(index=False).encode("utf-8"), "geoinsightlab_filtered.csv", "text/csv")
