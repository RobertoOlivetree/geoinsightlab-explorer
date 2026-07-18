import plotly.express as px
import streamlit as st

from utils.data_loader import available_numeric, filter_parishes, load_default_data
from utils.maps import point_map
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "Data Exploration",
    "Exploratory statistical and spatial analysis of the Porto building dataset.",
)

df = load_default_data()
parish_options = sorted(df["freguesia"].dropna().unique().tolist())

with st.sidebar:
    st.header("Filters")
    selected_parishes = st.multiselect(
        "Parish",
        parish_options,
        default=parish_options,
    )
    numeric = available_numeric(df)
    preferred = "numero_servicos_proximos"
    default_index = numeric.index(preferred) if preferred in numeric else 0
    variable = st.selectbox("Variable", numeric, index=default_index)
    max_points = st.slider("Maximum mapped points", 2000, 20000, 10000, 1000)

filtered = filter_parishes(df, selected_parishes)

scientific_note(
    "The connected dataset contains building-level attributes, demographic "
    "variables, service-accessibility indicators, stored clustering results "
    "and geographic coordinates."
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Buildings", f"{len(filtered):,}")
m2.metric("Parishes", filtered["freguesia"].nunique())
m3.metric("Mean services", f"{filtered['numero_servicos_proximos'].mean():.2f}")
m4.metric("Mean distance", f"{filtered['distancia_media_servicos'].mean():.1f} m")

st.subheader("Spatial distribution")
point_map(
    filtered,
    color_column=variable,
    tooltip_fields=[
        "osm_id",
        "designacao_simplificada",
        variable,
        "numero_servicos_proximos",
        "distancia_media_servicos",
    ],
    max_points=max_points,
)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        px.histogram(
            filtered,
            x=variable,
            nbins=40,
            marginal="box",
            title=f"Distribution of {variable}",
        ),
        use_container_width=True,
    )
with c2:
    parish_summary = (
        filtered.groupby("designacao_simplificada", as_index=False)[variable]
        .mean()
        .sort_values(variable, ascending=False)
    )
    st.plotly_chart(
        px.bar(
            parish_summary,
            x=variable,
            y="designacao_simplificada",
            orientation="h",
            title=f"Mean {variable} by parish",
        ),
        use_container_width=True,
    )

st.subheader("Descriptive statistics")
st.dataframe(
    filtered[available_numeric(filtered)].describe().T,
    use_container_width=True,
)

st.subheader("Data table")
display_cols = [
    "osm_id", "type", "designacao_simplificada", "area", "pop_total",
    "pop_64_mais", "numero_servicos_proximos",
    "distancia_media_servicos", "cluster_kmeans",
]
st.dataframe(filtered[display_cols], use_container_width=True, height=420)

st.download_button(
    "Download filtered data as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="geoinsightlab_filtered_data.csv",
    mime="text/csv",
)
