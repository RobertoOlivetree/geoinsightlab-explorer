from __future__ import annotations

import random

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="GEOInsightLab Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def create_demo_data() -> pd.DataFrame:
    """Create lightweight demonstration data.

    Replace this function later with a Parquet data loader.
    """
    random.seed(42)

    neighbourhoods = [
        "Aldoar",
        "Bonfim",
        "Campanhã",
        "Cedofeita",
        "Lordelo do Ouro",
        "Paranhos",
        "Ramalde",
    ]

    service_categories = [
        "Pharmacies",
        "Supermarkets",
        "Banks",
        "Post Offices",
        "Health Centres",
        "Parks",
    ]

    rows: list[dict[str, object]] = []

    for building_id in range(1, 501):
        neighbourhood = random.choice(neighbourhoods)
        latitude = 41.13 + random.random() * 0.06
        longitude = -8.68 + random.random() * 0.11

        for walking_speed in (0.5, 0.7, 0.9):
            base_accessibility = int(
                max(
                    0,
                    random.gauss(
                        7 + walking_speed * 10,
                        5,
                    ),
                )
            )

            accessible_categories = min(
                len(service_categories),
                max(0, int(base_accessibility / 4)),
            )

            rows.append(
                {
                    "building_id": building_id,
                    "neighbourhood": neighbourhood,
                    "latitude": latitude,
                    "longitude": longitude,
                    "walking_speed": walking_speed,
                    "accessible_services": base_accessibility,
                    "accessible_categories": accessible_categories,
                    "attractiveness_index": min(
                        1.0,
                        max(
                            0.0,
                            base_accessibility / 35
                            + random.uniform(-0.1, 0.1),
                        ),
                    ),
                }
            )

    return pd.DataFrame(rows)


data = create_demo_data()

with st.sidebar:
    st.title("GEOInsightLab")

    st.caption(
        "Interactive research demonstrator for spatial data science "
        "and spatial literacy."
    )

    st.divider()

    selected_speed = st.select_slider(
        "Walking speed",
        options=[0.5, 0.7, 0.9],
        value=0.7,
        format_func=lambda value: f"{value:.1f} m/s",
    )

    neighbourhood_options = sorted(data["neighbourhood"].unique())

    selected_neighbourhoods = st.multiselect(
        "Neighbourhoods",
        options=neighbourhood_options,
        default=neighbourhood_options,
    )

    st.divider()

    st.markdown(
        "[Project website](https://robertoolivetree.github.io/"
        "projects/geoinsightlab/)"
    )
    st.markdown(
        "[Source code](https://github.com/RobertoOlivetree/GEOinsightLab)"
    )


filtered = data[
    (data["walking_speed"] == selected_speed)
    & (data["neighbourhood"].isin(selected_neighbourhoods))
].copy()

st.title("GEOInsightLab Explorer")

st.subheader("Urban Accessibility")

st.write(
    "Explore how walking speed influences access to urban services "
    "at building level. This initial version uses demonstration data "
    "and will later be replaced with pre-processed research outputs."
)

if filtered.empty:
    st.warning("Select at least one neighbourhood.")
    st.stop()

average_services = filtered["accessible_services"].mean()
average_categories = filtered["accessible_categories"].mean()
without_services = (filtered["accessible_services"] == 0).mean() * 100
average_attractiveness = filtered["attractiveness_index"].mean()

metric_1, metric_2, metric_3, metric_4 = st.columns(4)

metric_1.metric(
    "Average accessible services",
    f"{average_services:.1f}",
)

metric_2.metric(
    "Average service categories",
    f"{average_categories:.1f}",
)

metric_3.metric(
    "Buildings without services",
    f"{without_services:.1f}%",
)

metric_4.metric(
    "Average attractiveness",
    f"{average_attractiveness:.2f}",
)

st.divider()

map_column, chart_column = st.columns([1.4, 1])

with map_column:
    st.subheader("Building-level distribution")

    st.map(
        filtered,
        latitude="latitude",
        longitude="longitude",
        size="accessible_services",
        use_container_width=True,
    )

with chart_column:
    st.subheader("Accessibility by neighbourhood")

    neighbourhood_summary = (
        filtered.groupby("neighbourhood", as_index=False)
        .agg(
            accessible_services=("accessible_services", "mean"),
            accessible_categories=("accessible_categories", "mean"),
        )
        .set_index("neighbourhood")
    )

    st.bar_chart(
        neighbourhood_summary[
            ["accessible_services", "accessible_categories"]
        ],
        use_container_width=True,
    )

st.divider()

st.subheader("Explore the data")

display_columns = [
    "building_id",
    "neighbourhood",
    "walking_speed",
    "accessible_services",
    "accessible_categories",
    "attractiveness_index",
]

st.dataframe(
    filtered[display_columns].sort_values(
        by="accessible_services",
        ascending=False,
    ),
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    label="Download selected data",
    data=filtered[display_columns].to_csv(index=False).encode("utf-8"),
    file_name="geoinsightlab_accessibility_demo.csv",
    mime="text/csv",
)

st.caption(
    "GEOInsightLab · Data Science for Spatial Literacy · "
    "Roberto de Oliveira Machado"
)
