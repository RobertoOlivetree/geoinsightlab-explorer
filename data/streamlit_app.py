from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st


DATA_PATH = Path("data/porto_spatial_explorer.parquet")

SERVICE_COLUMNS = [
    "Centro Saude",
    "Farmacias",
    "Hospitais",
    "Supermercados",
    "Bancos",
    "CTT",
    "Parques e jardins",
]

INDICATOR_LABELS = {
    "numero_servicos_proximos": "Nearby services",
    "distancia_media_servicos": "Average distance to services (m)",
    "pop_64_mais": "Population aged 65+",
    "pop_total": "Total population",
    "Centro Saude": "Health centres",
    "Farmacias": "Pharmacies",
    "Hospitais": "Hospitals",
    "Supermercados": "Supermarkets",
    "Bancos": "Banks",
    "CTT": "Post offices",
    "Parques e jardins": "Parks and gardens",
}

PARISH_LABEL = "designacao_simplificada"


st.set_page_config(
    page_title="GEOInsightLab Spatial Data Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading spatial research data...")
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_PATH}. "
            "Confirm that porto_spatial_explorer.parquet is inside the data folder."
        )

    df = pd.read_parquet(DATA_PATH, engine="fastparquet")

    numeric_columns = [
        "pop_total",
        "pop_64_mais",
        "numero_servicos_proximos",
        "distancia_media_servicos",
        *SERVICE_COLUMNS,
        "cluster_kmeans",
        "cluster_gmm",
        "cluster_agglo",
        "latitude",
        "longitude",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df[PARISH_LABEL] = (
        df[PARISH_LABEL]
        .fillna(df.get("freguesia"))
        .fillna("Unknown parish")
        .astype(str)
    )

    df["osm_id"] = df["osm_id"].astype(str)
    return df


def format_number(value: float | int, decimals: int = 1) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}"


def create_map(
    data: pd.DataFrame,
    indicator: str,
    tooltip_fields: list[str] | None = None,
) -> pdk.Deck:
    map_data = data.dropna(subset=["latitude", "longitude", indicator]).copy()

    if map_data.empty:
        return pdk.Deck()

    low = float(map_data[indicator].quantile(0.02))
    high = float(map_data[indicator].quantile(0.98))

    if high <= low:
        map_data["map_value"] = 0.5
    else:
        map_data["map_value"] = (
            (map_data[indicator].clip(low, high) - low) / (high - low)
        )

    map_data["radius"] = 18 + map_data["map_value"] * 55
    map_data["r"] = (35 + map_data["map_value"] * 205).astype(int)
    map_data["g"] = (110 + (1 - map_data["map_value"]) * 90).astype(int)
    map_data["b"] = (235 - map_data["map_value"] * 150).astype(int)

    center_lat = float(map_data["latitude"].mean())
    center_lon = float(map_data["longitude"].mean())

    tooltip_fields = tooltip_fields or [
        "osm_id",
        PARISH_LABEL,
        indicator,
    ]

    tooltip_lines = []
    for field in tooltip_fields:
        label = INDICATOR_LABELS.get(field, field.replace("_", " ").title())
        tooltip_lines.append(f"<b>{label}:</b> {{{field}}}")

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_data,
        get_position="[longitude, latitude]",
        get_radius="radius",
        get_fill_color="[r, g, b, 185]",
        get_line_color="[255, 255, 255, 80]",
        line_width_min_pixels=0.3,
        pickable=True,
        stroked=True,
        radius_min_pixels=2,
        radius_max_pixels=12,
    )

    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=11.2,
            pitch=0,
        ),
        map_style=None,
        tooltip={"html": "<br>".join(tooltip_lines)},
    )


def filter_controls(df: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    parishes = sorted(df[PARISH_LABEL].dropna().unique().tolist())

    selected_parishes = st.multiselect(
        "Parishes",
        options=parishes,
        default=parishes,
        key=f"{key_prefix}_parishes",
    )

    max_services = int(df["numero_servicos_proximos"].max())
    service_range = st.slider(
        "Number of nearby services",
        min_value=0,
        max_value=max_services,
        value=(0, max_services),
        key=f"{key_prefix}_services",
    )

    max_distance = int(
        max(1, df["distancia_media_servicos"].dropna().quantile(0.99))
    )
    distance_limit = st.slider(
        "Maximum average distance to services (m)",
        min_value=0,
        max_value=max_distance,
        value=max_distance,
        key=f"{key_prefix}_distance",
    )

    filtered = df[
        df[PARISH_LABEL].isin(selected_parishes)
        & df["numero_servicos_proximos"].between(*service_range)
        & (df["distancia_media_servicos"] <= distance_limit)
    ].copy()

    return filtered


def render_home(df: pd.DataFrame) -> None:
    st.title("GEOInsightLab Spatial Data Explorer")
    st.write(
        "Explore building-level spatial patterns in Porto using real research "
        "outputs on urban services, population aged 65 and over, average distance "
        "to services, and spatial clusters."
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Buildings", f"{len(df):,}")
    metric_2.metric(
        "Average nearby services",
        format_number(df["numero_servicos_proximos"].mean()),
    )
    metric_3.metric(
        "Average distance",
        f"{format_number(df['distancia_media_servicos'].mean(), 0)} m",
    )
    metric_4.metric(
        "Population aged 65+",
        format_number(df["pop_64_mais"].sum(), 0),
    )

    st.divider()

    left, right = st.columns([1.35, 1])

    with left:
        st.subheader("Spatial distribution of nearby services")
        st.pydeck_chart(
            create_map(
                df,
                "numero_servicos_proximos",
                ["osm_id", PARISH_LABEL, "numero_servicos_proximos",
                 "distancia_media_servicos", "pop_64_mais"],
            ),
            use_container_width=True,
        )

    with right:
        st.subheader("Parish profile")
        parish_summary = (
            df.groupby(PARISH_LABEL, as_index=False)
            .agg(
                buildings=("osm_id", "count"),
                average_services=("numero_servicos_proximos", "mean"),
                average_distance=("distancia_media_servicos", "mean"),
                population_65_plus=("pop_64_mais", "sum"),
            )
            .sort_values("average_services", ascending=False)
        )

        fig = px.bar(
            parish_summary,
            x="average_services",
            y=PARISH_LABEL,
            orientation="h",
            labels={
                "average_services": "Average nearby services",
                PARISH_LABEL: "",
            },
        )
        fig.update_layout(
            height=470,
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "The explorer uses pre-processed research outputs. It does not recompute "
        "the complete spatial workflow online."
    )


def render_map_explorer(df: pd.DataFrame) -> None:
    st.title("Map Explorer")

    with st.sidebar:
        st.subheader("Map filters")
        filtered = filter_controls(df, "map")

        indicator = st.selectbox(
            "Map indicator",
            options=list(INDICATOR_LABELS),
            format_func=lambda item: INDICATOR_LABELS[item],
            key="map_indicator",
        )

    if filtered.empty:
        st.warning("No buildings match the selected filters.")
        return

    st.caption(f"{len(filtered):,} buildings selected")

    metric_1, metric_2, metric_3 = st.columns(3)
    metric_1.metric(
        "Average nearby services",
        format_number(filtered["numero_servicos_proximos"].mean()),
    )
    metric_2.metric(
        "Average distance",
        f"{format_number(filtered['distancia_media_servicos'].mean(), 0)} m",
    )
    metric_3.metric(
        "Population aged 65+",
        format_number(filtered["pop_64_mais"].sum(), 0),
    )

    st.pydeck_chart(
        create_map(
            filtered,
            indicator,
            [
                "osm_id",
                PARISH_LABEL,
                indicator,
                "numero_servicos_proximos",
                "distancia_media_servicos",
                "pop_64_mais",
            ],
        ),
        use_container_width=True,
    )

    with st.expander("Selected data"):
        st.dataframe(
            filtered[
                [
                    "osm_id",
                    PARISH_LABEL,
                    "numero_servicos_proximos",
                    "distancia_media_servicos",
                    "pop_total",
                    "pop_64_mais",
                    *SERVICE_COLUMNS,
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_building_explorer(df: pd.DataFrame) -> None:
    st.title("Building Explorer")
    st.write(
        "Select a parish and a building to inspect its spatial and demographic profile."
    )

    parish = st.selectbox(
        "Parish",
        sorted(df[PARISH_LABEL].unique()),
        key="building_parish",
    )

    parish_df = df[df[PARISH_LABEL] == parish].copy()

    building_id = st.selectbox(
        "Building OSM ID",
        parish_df["osm_id"].sort_values().tolist(),
        key="building_id",
    )

    row = parish_df.loc[parish_df["osm_id"] == building_id].iloc[0]

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric(
        "Nearby services",
        format_number(row["numero_servicos_proximos"], 0),
    )
    metric_2.metric(
        "Average distance",
        f"{format_number(row['distancia_media_servicos'], 0)} m",
    )
    metric_3.metric(
        "Population aged 65+",
        format_number(row["pop_64_mais"], 0),
    )
    metric_4.metric(
        "Total population",
        format_number(row["pop_total"], 0),
    )

    left, right = st.columns([1.15, 1])

    with left:
        single = pd.DataFrame([row])
        st.pydeck_chart(
            create_map(
                single,
                "numero_servicos_proximos",
                ["osm_id", PARISH_LABEL, "numero_servicos_proximos"],
            ),
            use_container_width=True,
        )

    with right:
        service_profile = pd.DataFrame(
            {
                "Service category": [
                    INDICATOR_LABELS[column] for column in SERVICE_COLUMNS
                ],
                "Accessible services": [
                    float(row[column]) if pd.notna(row[column]) else 0
                    for column in SERVICE_COLUMNS
                ],
            }
        )

        fig = px.bar(
            service_profile,
            x="Accessible services",
            y="Service category",
            orientation="h",
        )
        fig.update_layout(
            height=430,
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster membership")
    cluster_1, cluster_2, cluster_3 = st.columns(3)
    cluster_1.metric("K-Means", format_number(row["cluster_kmeans"], 0))
    cluster_2.metric("Gaussian mixture", format_number(row["cluster_gmm"], 0))
    cluster_3.metric("Agglomerative", format_number(row["cluster_agglo"], 0))


def render_statistics(df: pd.DataFrame) -> None:
    st.title("Statistics")

    with st.sidebar:
        st.subheader("Statistical filters")
        filtered = filter_controls(df, "stats")

    if filtered.empty:
        st.warning("No buildings match the selected filters.")
        return

    indicator = st.selectbox(
        "Indicator",
        options=list(INDICATOR_LABELS),
        format_func=lambda item: INDICATOR_LABELS[item],
        key="stats_indicator",
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Mean", format_number(filtered[indicator].mean()))
    metric_2.metric("Median", format_number(filtered[indicator].median()))
    metric_3.metric(
        "25th percentile",
        format_number(filtered[indicator].quantile(0.25)),
    )
    metric_4.metric(
        "75th percentile",
        format_number(filtered[indicator].quantile(0.75)),
    )

    left, right = st.columns(2)

    with left:
        fig_hist = px.histogram(
            filtered,
            x=indicator,
            nbins=40,
            labels={indicator: INDICATOR_LABELS[indicator]},
        )
        fig_hist.update_layout(
            title="Distribution",
            margin=dict(l=0, r=0, t=45, b=0),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with right:
        fig_box = px.box(
            filtered,
            x=PARISH_LABEL,
            y=indicator,
            labels={
                PARISH_LABEL: "Parish",
                indicator: INDICATOR_LABELS[indicator],
            },
        )
        fig_box.update_layout(
            title="Parish comparison",
            margin=dict(l=0, r=0, t=45, b=0),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    summary = (
        filtered.groupby(PARISH_LABEL)[
            [
                "numero_servicos_proximos",
                "distancia_media_servicos",
                "pop_64_mais",
            ]
        ]
        .agg(["count", "mean", "median"])
        .round(2)
    )
    st.subheader("Summary table")
    st.dataframe(summary, use_container_width=True)


def render_cluster_explorer(df: pd.DataFrame) -> None:
    st.title("Cluster Explorer")
    st.write(
        "Compare building classifications produced by three clustering methods."
    )

    method = st.selectbox(
        "Clustering method",
        options=["cluster_kmeans", "cluster_gmm", "cluster_agglo"],
        format_func=lambda item: {
            "cluster_kmeans": "K-Means",
            "cluster_gmm": "Gaussian mixture model",
            "cluster_agglo": "Agglomerative clustering",
        }[item],
    )

    available_clusters = sorted(
        int(value)
        for value in df[method].dropna().unique()
    )

    selected_clusters = st.multiselect(
        "Clusters",
        options=available_clusters,
        default=available_clusters,
    )

    filtered = df[df[method].isin(selected_clusters)].copy()

    left, right = st.columns([1.3, 1])

    with left:
        st.pydeck_chart(
            create_map(
                filtered,
                method,
                ["osm_id", PARISH_LABEL, method,
                 "numero_servicos_proximos", "distancia_media_servicos"],
            ),
            use_container_width=True,
        )

    with right:
        cluster_summary = (
            filtered.groupby(method, as_index=False)
            .agg(
                buildings=("osm_id", "count"),
                average_services=("numero_servicos_proximos", "mean"),
                average_distance=("distancia_media_servicos", "mean"),
                population_65_plus=("pop_64_mais", "sum"),
            )
        )

        fig = px.bar(
            cluster_summary,
            x=method,
            y="average_services",
            hover_data=[
                "buildings",
                "average_distance",
                "population_65_plus",
            ],
            labels={
                method: "Cluster",
                "average_services": "Average nearby services",
            },
        )
        fig.update_layout(
            margin=dict(l=0, r=0, t=10, b=0),
            height=430,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster profiles")
    st.dataframe(
        cluster_summary.round(2),
        use_container_width=True,
        hide_index=True,
    )


def render_relationships(df: pd.DataFrame) -> None:
    st.title("Relationships")
    st.write(
        "Explore statistical relationships between demographic and service indicators."
    )

    numeric_options = list(INDICATOR_LABELS)

    x_indicator = st.selectbox(
        "Horizontal axis",
        options=numeric_options,
        index=numeric_options.index("pop_64_mais"),
        format_func=lambda item: INDICATOR_LABELS[item],
    )

    y_indicator = st.selectbox(
        "Vertical axis",
        options=numeric_options,
        index=numeric_options.index("distancia_media_servicos"),
        format_func=lambda item: INDICATOR_LABELS[item],
    )

    sample_size = min(5000, len(df))
    sample = df[[x_indicator, y_indicator, PARISH_LABEL]].dropna()
    if len(sample) > sample_size:
        sample = sample.sample(sample_size, random_state=42)

    fig = px.scatter(
        sample,
        x=x_indicator,
        y=y_indicator,
        color=PARISH_LABEL,
        opacity=0.45,
        labels={
            x_indicator: INDICATOR_LABELS[x_indicator],
            y_indicator: INDICATOR_LABELS[y_indicator],
            PARISH_LABEL: "Parish",
        },
        trendline="ols",
    )
    fig.update_layout(
        height=600,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    correlation_columns = [
        "numero_servicos_proximos",
        "distancia_media_servicos",
        "pop_total",
        "pop_64_mais",
        *SERVICE_COLUMNS,
    ]

    correlation = df[correlation_columns].corr(numeric_only=True)

    heatmap = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        labels={"color": "Correlation"},
    )
    heatmap.update_layout(
        title="Correlation matrix",
        height=700,
        margin=dict(l=0, r=0, t=50, b=0),
    )
    st.plotly_chart(heatmap, use_container_width=True)


def render_about() -> None:
    st.title("About")
    st.markdown(
        """
        **GEOInsightLab** is an open research platform integrating Geographic
        Information Science, spatial data science, spatial statistics,
        machine learning, explainable artificial intelligence, and
        interactive geographic visualisation.

        This application presents selected pre-processed outputs from research
        on building-level urban services, demographic structure, and spatial
        patterns in Porto, Portugal.

        **Important methodological note:** the application supports exploration
        and communication of existing research outputs. It does not reproduce
        the complete computational workflow online.

        **Author:** Roberto de Oliveira Machado  
        **Project:** [GEOInsightLab](https://robertoolivetree.github.io/projects/geoinsightlab/)  
        **Code:** [GitHub](https://github.com/RobertoOlivetree/GEOInsightLab)
        """
    )


def main() -> None:
    try:
        df = load_data()
    except Exception as exc:
        st.error("The application could not load the research dataset.")
        st.exception(exc)
        st.stop()

    with st.sidebar:
        st.title("🌍 GEOInsightLab")
        st.caption("Spatial Data Explorer")

        page = st.radio(
            "Navigation",
            [
                "Home",
                "Map Explorer",
                "Building Explorer",
                "Statistics",
                "Cluster Explorer",
                "Relationships",
                "About",
            ],
        )

        st.divider()
        st.markdown(
            "[Project website](https://robertoolivetree.github.io/"
            "projects/geoinsightlab/)"
        )
        st.markdown(
            "[Research code](https://github.com/RobertoOlivetree/GEOInsightLab)"
        )

    if page == "Home":
        render_home(df)
    elif page == "Map Explorer":
        render_map_explorer(df)
    elif page == "Building Explorer":
        render_building_explorer(df)
    elif page == "Statistics":
        render_statistics(df)
    elif page == "Cluster Explorer":
        render_cluster_explorer(df)
    elif page == "Relationships":
        render_relationships(df)
    else:
        render_about()


if __name__ == "__main__":
    main()
