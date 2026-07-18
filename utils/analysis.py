from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def modelling_matrix(df: pd.DataFrame, features: list[str]):
    clean = df[features].replace([np.inf, -np.inf], np.nan).dropna()
    scaler = StandardScaler()
    return clean, scaler.fit_transform(clean), scaler


def run_clustering(df, features, algorithm, n_clusters, sample_size=6000):
    clean, X, scaler = modelling_matrix(df, features)
    if len(clean) > sample_size:
        idx = clean.sample(sample_size, random_state=42).index
        clean = clean.loc[idx]
        X = scaler.transform(clean[features])
    if algorithm == "K-Means":
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
        labels = model.fit_predict(X)
    elif algorithm == "Gaussian Mixture Model":
        model = GaussianMixture(n_components=n_clusters, random_state=42, covariance_type="full")
        labels = model.fit_predict(X)
    else:
        model = AgglomerativeClustering(n_clusters=n_clusters)
        labels = model.fit_predict(X)
    out = df.loc[clean.index].copy()
    out["cluster_recomputed"] = labels.astype(str)
    score = silhouette_score(X, labels, sample_size=min(3000, len(X)), random_state=42) if len(set(labels)) > 1 else float("nan")
    return out, score


def attractiveness_index(df: pd.DataFrame, features: list[str]):
    work = df[features].replace([np.inf,-np.inf], np.nan).copy()
    work = work.fillna(work.median(numeric_only=True))
    # Distance is a cost: lower distance should increase attractiveness.
    oriented = work.copy()
    if "distancia_media_servicos" in oriented:
        oriented["distancia_media_servicos"] = -oriented["distancia_media_servicos"]
    X = StandardScaler().fit_transform(oriented)
    pca = PCA().fit(X)
    score = pca.transform(X)[:, 0]
    if np.corrcoef(score, oriented.drop(columns=["distancia_media_servicos"], errors="ignore").sum(axis=1))[0,1] < 0:
        score = -score
        pca.components_[0] *= -1
    index = MinMaxScaler().fit_transform(score.reshape(-1,1)).ravel()
    result = df.copy()
    result["attractiveness_index"] = index
    result["attractiveness_class"] = pd.qcut(index, 5, labels=["Very low","Low","Moderate","High","Very high"], duplicates="drop")
    loadings = pd.DataFrame({"Variable": features, "PC1 loading": pca.components_[0]})
    return result, pca, loadings


def train_explainer(df: pd.DataFrame, target: str, features: list[str], model_name: str):
    clean = df[[target, *features]].replace([np.inf,-np.inf], np.nan).dropna()
    X = clean[features]
    y = clean[target].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    if model_name == "Decision Tree":
        model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=250, min_samples_leaf=5, random_state=42, n_jobs=-1, class_weight="balanced")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    importance = pd.DataFrame({"Variable":features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
    return model, accuracy_score(y_test,pred), pd.DataFrame(report).T, importance, clean
