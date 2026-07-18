import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

@st.cache_data(show_spinner=False)
def cluster_validation(X: pd.DataFrame, k_min: int = 2, k_max: int = 8) -> pd.DataFrame:
    sample = X.dropna()
    if len(sample) > 8000:
        sample = sample.sample(8000, random_state=42)
    scaled = StandardScaler().fit_transform(sample)
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(scaled, labels),
        })
    return pd.DataFrame(rows)

@st.cache_resource(show_spinner=False)
def fit_cluster_explainer(X: pd.DataFrame, y: pd.Series, model_name: str):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    if model_name == "Decision Tree":
        estimator = DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, random_state=42
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )
    pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": pipe.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False)
    return pipe, X_test, y_test, pred, importance

@st.cache_data(show_spinner=False)
def pca_scores(X: pd.DataFrame):
    clean = X.dropna().copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean)
    pca = PCA()
    transformed = pca.fit_transform(scaled)
    loadings = pd.DataFrame(
        pca.components_.T,
        index=clean.columns,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)],
    )
    scores = pd.Series(transformed[:, 0], index=clean.index, name="PC1_score")
    explained = pd.Series(
        pca.explained_variance_ratio_,
        index=[f"PC{i+1}" for i in range(pca.n_components_)],
        name="explained_variance_ratio",
    )
    return scores, loadings, explained
