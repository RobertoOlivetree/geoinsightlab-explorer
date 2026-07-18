from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "porto_spatial_explorer.parquet"

SERVICE_COLUMNS = [
    "Centro Saude", "Farmacias", "Hospitais", "Supermercados",
    "Bancos", "CTT", "Parques e jardins",
]
NUMERIC_COLUMNS = [
    "area", "pop_total", "pop_64_mais", "numero_servicos_proximos",
    "distancia_media_servicos", *SERVICE_COLUMNS,
]
CLUSTER_COLUMNS = {
    "K-Means": "cluster_kmeans",
    "Gaussian Mixture Model": "cluster_gmm",
    "Agglomerative": "cluster_agglo",
}

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    required = {"latitude", "longitude", "freguesia", *NUMERIC_COLUMNS}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return df


def filter_data(df: pd.DataFrame, parishes: list[str] | None) -> pd.DataFrame:
    if not parishes:
        return df
    return df[df["designacao_simplificada"].isin(parishes)].copy()
