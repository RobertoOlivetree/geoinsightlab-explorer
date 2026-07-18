import plotly.express as px
import streamlit as st

from utils.data_loader import CLUSTER_COLUMNS, MODEL_FEATURES, load_default_data
from utils.maps import point_map
from utils.modeling import cluster_validation
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "Spatial Clustering",
    "Comparison and interpretation of the clustering solutions stored in the dataset.",
)

df = load_default_data()
method = st.sidebar.selectbox("Clustering method", list(CLUSTER_COLUMNS))
cluster_col = CLUSTER_COLUMNS[method]

scientific_note(
    "The dataset contains stored K-means, Gaussian Mixture and Agglomerative "
    "cluster assignments. The validation panel recomputes K-means criteria on "
    "the available analytical variables and is identified as an interactive diagnostic."
)

c1, c2, c3 = st.columns(3)
counts = df[cluster_col].value_counts().sort_index()
c1.metric("Method", method)
c2.metric("Clusters", int(df[cluster_col].nunique()))
c3.metric("Largest cluster", f"{int(counts.max()):,} buildings")

st.subheader("Cluster map")
point_map(
    df,
    color_column=cluster_col,
    tooltip_fields=["osm_id", "designacao_simplificada", cluster_col],
    max_points=14000,
)

features = [c for c in MODEL_FEATURES if c in df.columns]
selected_features = st.multiselect(
    "Variables used for validation and profiling",
    features,
    default=[
        "numero_servicos_proximos",
        "distancia_media_servicos",
        "pop_64_mais",
    ],
)

if selected_features:
    st.subheader("Interactive K-means validation")
    validation = cluster_validation(df[selected_features])
    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(
            px.line(validation, x="k", y="inertia", markers=True, title="Elbow criterion"),
            use_container_width=True,
        )
    with v2:
        st.plotly_chart(
            px.line(validation, x="k", y="silhouette", markers=True, title="Silhouette criterion"),
            use_container_width=True,
        )

    st.subheader("Stored cluster profiles")
    profile = df.groupby(cluster_col)[selected_features].mean().round(3)
    st.dataframe(profile, use_container_width=True)
    long = profile.reset_index().melt(
        id_vars=cluster_col, var_name="Variable", value_name="Mean"
    )
    st.plotly_chart(
        px.bar(
            long,
            x="Variable",
            y="Mean",
            color=cluster_col,
            barmode="group",
            title=f"{method} cluster profiles",
        ),
        use_container_width=True,
    )
