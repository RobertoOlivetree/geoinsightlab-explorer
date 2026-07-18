import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import SERVICE_COLUMNS, load_default_data
from utils.maps import point_map
from utils.modeling import pca_scores
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "Urban Attractiveness",
    "PCA-based exploratory reconstruction using the service-accessibility variables.",
)

df = load_default_data()
default_vars = ["numero_servicos_proximos", "distancia_media_servicos", *SERVICE_COLUMNS]
variables = st.multiselect(
    "Variables included in PCA",
    [c for c in default_vars if c in df.columns],
    default=[c for c in default_vars if c in df.columns],
)

scientific_note(
    "The dataset does not include the final validated Urban Attractiveness "
    "Index as a dedicated field. This page therefore provides an explicitly "
    "labelled exploratory PCA reconstruction and does not present it as the "
    "final thesis index."
)

if len(variables) < 2:
    st.warning("Select at least two variables.")
    st.stop()

scores, loadings, explained = pca_scores(df[variables])
result = df.loc[scores.index].copy()
result["exploratory_pc1"] = scores
result["attractiveness_class"] = pd.qcut(
    result["exploratory_pc1"],
    q=5,
    labels=["Very low", "Low", "Moderate", "High", "Very high"],
    duplicates="drop",
)

c1, c2, c3 = st.columns(3)
c1.metric("Variables", len(variables))
c2.metric("PC1 variance", f"{100 * explained.iloc[0]:.2f}%")
c3.metric("Buildings", f"{len(result):,}")

st.subheader("Explained variance")
explained_df = explained.head(min(8, len(explained))).reset_index()
explained_df.columns = ["Component", "Explained variance ratio"]
st.plotly_chart(
    px.bar(
        explained_df,
        x="Component",
        y="Explained variance ratio",
        title="PCA explained variance",
    ),
    use_container_width=True,
)

st.subheader("PC1 loadings")
pc1 = loadings[["PC1"]].reset_index().rename(columns={"index": "Variable"})
st.plotly_chart(
    px.bar(
        pc1.sort_values("PC1"),
        x="PC1",
        y="Variable",
        orientation="h",
        title="First-component loadings",
    ),
    use_container_width=True,
)

st.subheader("Exploratory spatial score")
point_map(
    result,
    color_column="exploratory_pc1",
    tooltip_fields=[
        "osm_id", "designacao_simplificada",
        "exploratory_pc1", "attractiveness_class",
    ],
    max_points=15000,
)

st.subheader("Class distribution")
class_counts = (
    result["attractiveness_class"].value_counts(sort=False).reset_index()
)
class_counts.columns = ["Class", "Buildings"]
st.plotly_chart(
    px.bar(class_counts, x="Class", y="Buildings"),
    use_container_width=True,
)
