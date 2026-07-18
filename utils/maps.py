import pandas as pd
import pydeck as pdk
import streamlit as st

def point_map(
    df: pd.DataFrame,
    color_column: str | None = None,
    tooltip_fields: list[str] | None = None,
    max_points: int = 12000,
    radius: int = 22,
) -> None:
    required = {"latitude", "longitude"}
    if not required.issubset(df.columns):
        st.warning("Latitude and longitude are unavailable.")
        return

    data = df.dropna(subset=["latitude", "longitude"]).copy()
    if len(data) > max_points:
        data = data.sample(max_points, random_state=42)

    if color_column and color_column in data.columns:
        values = pd.to_numeric(data[color_column], errors="coerce")
        if values.notna().any():
            low, high = values.quantile([0.02, 0.98])
            spread = max(float(high - low), 1e-9)
            scaled = ((values - low) / spread).clip(0, 1).fillna(0.5)
            data["_color"] = scaled.apply(
                lambda x: [int(35 + 210*x), int(160 - 90*x), int(220 - 130*x), 170]
            )
        else:
            categories = data[color_column].astype("category").cat.codes
            data["_color"] = categories.apply(
                lambda x: [50 + (x * 53) % 190, 90 + (x * 71) % 150, 130 + (x * 37) % 120, 180]
            )
    else:
        data["_color"] = [[46, 139, 87, 165]] * len(data)

    fields = tooltip_fields or [
        c for c in ["osm_id", "freguesia", color_column] if c and c in data.columns
    ]
    tooltip_html = "<br/>".join([f"<b>{field}:</b> {{{field}}}" for field in fields])

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=data,
        get_position="[longitude, latitude]",
        get_fill_color="_color",
        get_radius=radius,
        radius_min_pixels=1.5,
        radius_max_pixels=8,
        pickable=True,
        auto_highlight=True,
    )
    view = pdk.ViewState(
        latitude=float(data["latitude"].mean()),
        longitude=float(data["longitude"].mean()),
        zoom=11.2,
        pitch=0,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view,
            tooltip={"html": tooltip_html},
            map_style=None,
        ),
        use_container_width=True,
    )
