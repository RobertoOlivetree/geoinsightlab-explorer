import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from utils.data_loader import available_numeric, load_default_data
from utils.maps import point_map
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "Spatial Diagnostics",
    "Nearest-neighbour diagnostics for building-level variables.",
)

df = load_default_data()
numeric = available_numeric(df)
preferred = "numero_servicos_proximos"
variable = st.sidebar.selectbox(
    "Diagnostic variable",
    numeric,
    index=numeric.index(preferred) if preferred in numeric else 0,
)
k = st.sidebar.slider("Number of neighbours", 4, 24, 12)

scientific_note(
    "This interactive diagnostic uses geographic coordinates and a K-nearest-"
    "neighbour structure. It is an exploratory implementation and is not labelled "
    "as a replacement for the final residual LISA analysis reported in the thesis."
)

work = df[["latitude", "longitude", variable, "osm_id", "designacao_simplificada"]].dropna().copy()
if len(work) > 12000:
    work = work.sample(12000, random_state=42)

coords = work[["latitude", "longitude"]].to_numpy()
nbrs = NearestNeighbors(n_neighbors=k + 1).fit(coords)
indices = nbrs.kneighbors(coords, return_distance=False)[:, 1:]
values = work[variable].to_numpy(dtype=float)
local_mean = values[indices].mean(axis=1)
z = StandardScaler().fit_transform(values.reshape(-1, 1)).ravel()
lag_z = StandardScaler().fit_transform(local_mean.reshape(-1, 1)).ravel()

work["standardised_value"] = z
work["spatial_lag"] = lag_z
work["diagnostic_product"] = z * lag_z
work["quadrant"] = np.select(
    [
        (z >= 0) & (lag_z >= 0),
        (z < 0) & (lag_z < 0),
        (z >= 0) & (lag_z < 0),
        (z < 0) & (lag_z >= 0),
    ],
    ["High–High", "Low–Low", "High–Low", "Low–High"],
    default="Undefined",
)

correlation = float(np.corrcoef(z, lag_z)[0, 1])
c1, c2, c3 = st.columns(3)
c1.metric("Sample", f"{len(work):,}")
c2.metric("Neighbours", k)
c3.metric("Value–lag correlation", f"{correlation:.3f}")

st.subheader("Value versus spatial lag")
st.plotly_chart(
    px.scatter(
        work,
        x="standardised_value",
        y="spatial_lag",
        color="quadrant",
        hover_data=["osm_id", "designacao_simplificada"],
        title=f"Nearest-neighbour diagnostic for {variable}",
    ),
    use_container_width=True,
)

st.subheader("Spatial diagnostic map")
point_map(
    work,
    color_column="diagnostic_product",
    tooltip_fields=[
        "osm_id", "designacao_simplificada", variable,
        "quadrant", "diagnostic_product",
    ],
    max_points=12000,
)

st.subheader("Quadrant counts")
counts = work["quadrant"].value_counts().reset_index()
counts.columns = ["Quadrant", "Buildings"]
st.dataframe(counts, use_container_width=True)
