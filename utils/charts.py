from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shapely import wkt
from shapely.geometry import mapping


def _sample_for_map(df: pd.DataFrame, max_features: int) -> pd.DataFrame:
    if len(df) <= max_features:
        return df.copy()
    return df.sample(max_features, random_state=42).copy()


def point_map(df: pd.DataFrame, color: str, hover: list[str] | None = None, max_points: int = 12000):
    plot_df = df.dropna(subset=["latitude", "longitude", color]).copy()
    plot_df = _sample_for_map(plot_df, max_points)
    hover = hover or ["designacao_simplificada", "numero_servicos_proximos", "distancia_media_servicos"]
    continuous = pd.api.types.is_numeric_dtype(plot_df[color]) and plot_df[color].nunique() > 12
    fig = px.scatter_map(
        plot_df,
        lat="latitude",
        lon="longitude",
        color=color,
        hover_data=[c for c in hover if c in plot_df.columns],
        zoom=11,
        height=680,
        color_continuous_scale="Viridis" if continuous else None,
        opacity=0.72,
    )
    fig.update_layout(map_style="carto-positron", margin=dict(l=0, r=0, t=0, b=0))
    return fig


def polygon_map(
    df: pd.DataFrame,
    color: str,
    hover: list[str] | None = None,
    max_features: int = 7000,
):
    required = {"geometry_wkt", color}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing polygon map columns: {', '.join(sorted(missing))}")

    plot_df = df.dropna(subset=["geometry_wkt", color]).copy()
    plot_df = _sample_for_map(plot_df, max_features).reset_index(drop=True)
    plot_df["feature_id"] = plot_df.index.astype(str)

    features = []
    valid_rows = []
    for idx, row in plot_df.iterrows():
        try:
            geometry = wkt.loads(row["geometry_wkt"])
            if geometry.is_empty:
                continue
            features.append(
                {
                    "type": "Feature",
                    "id": row["feature_id"],
                    "properties": {"feature_id": row["feature_id"]},
                    "geometry": mapping(geometry),
                }
            )
            valid_rows.append(idx)
        except Exception:
            continue

    if not features:
        raise ValueError("No valid building polygons were found in geometry_wkt.")

    plot_df = plot_df.loc[valid_rows].copy()
    geojson = {"type": "FeatureCollection", "features": features}
    hover = hover or ["designacao_simplificada", "numero_servicos_proximos", "distancia_media_servicos"]
    hover_cols = [c for c in hover if c in plot_df.columns]

    continuous = pd.api.types.is_numeric_dtype(plot_df[color]) and plot_df[color].nunique() > 12
    if not continuous:
        plot_df[color] = plot_df[color].astype(str)

    fig = px.choropleth_map(
        plot_df,
        geojson=geojson,
        locations="feature_id",
        featureidkey="properties.feature_id",
        color=color,
        hover_data=hover_cols,
        color_continuous_scale="Viridis" if continuous else None,
        opacity=0.82,
        map_style="carto-positron",
        center={"lat": float(plot_df["latitude"].mean()), "lon": float(plot_df["longitude"].mean())},
        zoom=11.2,
        height=720,
    )
    fig.update_traces(marker_line_width=0.15, marker_line_color="rgba(35,35,35,0.45)")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig, len(plot_df), len(df)


def histogram(df: pd.DataFrame, variable: str):
    fig = px.histogram(df, x=variable, nbins=45, marginal="box", height=420)
    fig.update_layout(margin=dict(l=10, r=10, t=25, b=10), yaxis_title="Buildings")
    return fig


def correlation_heatmap(df: pd.DataFrame, columns: list[str]):
    corr = df[columns].corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        height=650,
    )
    fig.update_layout(margin=dict(l=10, r=10, t=35, b=10))
    return fig


def cluster_profile(df: pd.DataFrame, cluster_col: str, features: list[str]):
    profiles = df.groupby(cluster_col)[features].mean(numeric_only=True)
    scaled = (profiles - profiles.mean()) / profiles.std(ddof=0).replace(0, 1)
    long = scaled.reset_index().melt(id_vars=cluster_col, var_name="Variable", value_name="z-score")
    fig = px.line(long, x="Variable", y="z-score", color=cluster_col, markers=True, height=480)
    fig.update_layout(xaxis_tickangle=-35, margin=dict(l=10, r=10, t=25, b=10))
    return fig, profiles


def scree_plot(explained: np.ndarray):
    cumulative = np.cumsum(explained)
    fig = go.Figure()
    fig.add_bar(x=np.arange(1, len(explained) + 1), y=explained * 100, name="Individual")
    fig.add_scatter(
        x=np.arange(1, len(explained) + 1),
        y=cumulative * 100,
        mode="lines+markers",
        name="Cumulative",
    )
    fig.update_layout(xaxis_title="Principal component", yaxis_title="Explained variance (%)", height=420)
    return fig
