from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def point_map(df: pd.DataFrame, color: str, hover: list[str] | None = None, max_points: int = 12000):
    plot_df = df.dropna(subset=["latitude", "longitude", color]).copy()
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(max_points, random_state=42)
    hover = hover or ["designacao_simplificada", "numero_servicos_proximos", "distancia_media_servicos"]
    continuous = pd.api.types.is_numeric_dtype(plot_df[color]) and plot_df[color].nunique() > 12
    fig = px.scatter_map(
        plot_df,
        lat="latitude", lon="longitude", color=color,
        hover_data=[c for c in hover if c in plot_df.columns],
        zoom=11, height=650,
        color_continuous_scale="Viridis" if continuous else None,
        opacity=0.72,
    )
    fig.update_layout(map_style="carto-positron", margin=dict(l=0,r=0,t=0,b=0))
    return fig


def histogram(df: pd.DataFrame, variable: str):
    fig = px.histogram(df, x=variable, nbins=45, marginal="box", height=420)
    fig.update_layout(margin=dict(l=10,r=10,t=25,b=10), yaxis_title="Edifícios")
    return fig


def correlation_heatmap(df: pd.DataFrame, columns: list[str]):
    corr = df[columns].corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", height=650)
    fig.update_layout(margin=dict(l=10,r=10,t=35,b=10))
    return fig


def cluster_profile(df: pd.DataFrame, cluster_col: str, features: list[str]):
    profiles = df.groupby(cluster_col)[features].mean(numeric_only=True)
    scaled = (profiles - profiles.mean()) / profiles.std(ddof=0).replace(0, 1)
    long = scaled.reset_index().melt(id_vars=cluster_col, var_name="Variável", value_name="z-score")
    fig = px.line(long, x="Variável", y="z-score", color=cluster_col, markers=True, height=480)
    fig.update_layout(xaxis_tickangle=-35, margin=dict(l=10,r=10,t=25,b=10))
    return fig, profiles


def scree_plot(explained: np.ndarray):
    cumulative = np.cumsum(explained)
    fig = go.Figure()
    fig.add_bar(x=np.arange(1, len(explained)+1), y=explained*100, name="Individual")
    fig.add_scatter(x=np.arange(1, len(explained)+1), y=cumulative*100, mode="lines+markers", name="Cumulative")
    fig.update_layout(xaxis_title="Principal component", yaxis_title="Explained variance (%)", height=420)
    return fig
