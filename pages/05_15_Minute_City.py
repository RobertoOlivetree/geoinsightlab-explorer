import plotly.express as px
import streamlit as st

from utils.data_loader import SERVICE_COLUMNS, filter_parishes, load_default_data
from utils.maps import point_map
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "15-Minute City",
    "Building-level accessibility to essential services in the Porto case study.",
)

df = load_default_data()
parishes = sorted(df["freguesia"].dropna().unique().tolist())

with st.sidebar:
    selected_parishes = st.multiselect("Parish", parishes, default=parishes)
    service = st.selectbox("Service category", SERVICE_COLUMNS)
    availability = st.radio(
        "Accessibility class",
        ["All buildings", "At least one accessible service", "No accessible service"],
    )

filtered = filter_parishes(df, selected_parishes)
if availability == "At least one accessible service":
    filtered = filtered[filtered[service] > 0]
elif availability == "No accessible service":
    filtered = filtered[filtered[service] == 0]

scientific_note(
    "This page uses the service-accessibility counts already stored in the "
    "project dataset. It does not alter the distance threshold or recompute "
    "network accessibility."
)

total = len(filter_parishes(df, selected_parishes))
covered = int((filter_parishes(df, selected_parishes)[service] > 0).sum())
coverage = 100 * covered / total if total else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Service", service)
c2.metric("Buildings analysed", f"{total:,}")
c3.metric("Buildings with access", f"{covered:,}")
c4.metric("Coverage", f"{coverage:.1f}%")

st.subheader("Accessibility map")
point_map(
    filtered,
    color_column=service,
    tooltip_fields=[
        "osm_id", "designacao_simplificada", service,
        "numero_servicos_proximos", "distancia_media_servicos",
    ],
    max_points=15000,
)

summary = (
    filter_parishes(df, selected_parishes)
    .groupby("designacao_simplificada")
    .agg(
        buildings=("osm_id", "count"),
        buildings_with_access=(service, lambda s: int((s > 0).sum())),
        mean_accessible_services=(service, "mean"),
    )
    .reset_index()
)
summary["coverage_percent"] = (
    100 * summary["buildings_with_access"] / summary["buildings"]
)

st.subheader("Coverage by parish")
st.plotly_chart(
    px.bar(
        summary.sort_values("coverage_percent"),
        x="coverage_percent",
        y="designacao_simplificada",
        orientation="h",
        title=f"{service} coverage by parish",
        labels={"coverage_percent": "Coverage (%)"},
    ),
    use_container_width=True,
)
st.dataframe(summary.round(2), use_container_width=True)
