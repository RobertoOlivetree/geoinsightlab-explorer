from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "porto_spatial_explorer.parquet"

SERVICE_COLUMNS = [
    "Centro Saude",
    "Farmacias",
    "Hospitais",
    "Supermercados",
    "Bancos",
    "CTT",
    "Parques e jardins",
]

CLUSTER_COLUMNS = {
    "K-means": "cluster_kmeans",
    "Gaussian Mixture": "cluster_gmm",
    "Agglomerative": "cluster_agglo",
}

MODEL_FEATURES = [
    "area",
    "pop_total",
    "pop_64_mais",
    "numero_servicos_proximos",
    "distancia_media_servicos",
    *SERVICE_COLUMNS,
]

@st.cache_data(show_spinner=False)
def load_default_data() -> pd.DataFrame:
    if not DEFAULT_DATA.exists():
        raise FileNotFoundError(
            "The file data/porto_spatial_explorer.parquet was not found."
        )
    return pd.read_parquet(DEFAULT_DATA)

def filter_parishes(df: pd.DataFrame, parishes: list[str]) -> pd.DataFrame:
    if not parishes or "freguesia" not in df.columns:
        return df.copy()
    return df[df["freguesia"].isin(parishes)].copy()

def available_numeric(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()

def clean_model_frame(df: pd.DataFrame, target: str):
    cols = [c for c in MODEL_FEATURES if c in df.columns] + [target]
    return df[cols].dropna().copy()
