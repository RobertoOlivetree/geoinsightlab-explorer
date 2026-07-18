import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, SERVICE_COLUMNS, CLUSTER_COLUMNS

configure_page("Model Performance", "⚖️")
page_intro("Model Performance", "Compare supervised models that reproduce a selected stored cluster solution.")

df = load_data()
parishes = parish_filter(df, "perf_parishes")
view = filter_data(df, parishes)

target = CLUSTER_COLUMNS[st.selectbox("Target clustering", list(CLUSTER_COLUMNS))]
available_features = [
    "numero_servicos_proximos",
    "distancia_media_servicos",
    "pop_total",
    "pop_64_mais",
    *SERVICE_COLUMNS,
]
features = st.multiselect(
    "Predictors",
    available_features,
    default=["numero_servicos_proximos", "distancia_media_servicos", *SERVICE_COLUMNS],
)

if st.button("Compare models", type="primary"):
    if len(features) < 2:
        st.warning("Select at least two predictors.")
        st.stop()

    clean = view[[target, *features]].copy()
    clean[target] = clean[target].where(clean[target].notna())
    clean = clean.dropna(subset=[target])

    for column in features:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(axis=1, how="all")
    usable_features = [column for column in features if column in clean.columns]

    if len(usable_features) < 2:
        st.error("The selected predictors do not contain enough valid numeric information.")
        st.stop()

    if len(clean) > 12000:
        clean = clean.sample(12000, random_state=42)

    X = clean[usable_features]
    y = clean[target].astype(str)
    class_counts = y.value_counts()

    if y.nunique() < 2:
        st.error("The selected data contain only one target class. Select more parishes or another cluster solution.")
        st.stop()

    min_class_count = int(class_counts.min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        st.error("At least two observations are required in every target class for cross-validation.")
        st.stop()

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    def model_pipeline(estimator):
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator),
            ]
        )

    models = {
        "Decision Tree": model_pipeline(
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42, class_weight="balanced")
        ),
        "Random Forest": model_pipeline(
            RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42,
                class_weight="balanced",
            )
        ),
        "Gradient Boosting": model_pipeline(
            HistGradientBoostingClassifier(max_iter=160, random_state=42)
        ),
    }

    rows = []
    failures = []
    with st.spinner("Cross-validating models…"):
        for name, model in models.items():
            try:
                scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=1, error_score="raise")
                rows.append(
                    {
                        "Model": name,
                        "Mean accuracy": float(scores.mean()),
                        "Standard deviation": float(scores.std()),
                        "CV folds": n_splits,
                    }
                )
            except Exception as exc:
                failures.append(f"{name}: {exc}")

    if not rows:
        st.error("The comparison could not be completed with the selected data.")
        for failure in failures:
            st.caption(failure)
        st.stop()

    results = pd.DataFrame(rows).sort_values("Mean accuracy", ascending=False)
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.bar(
            results,
            x="Model",
            y="Mean accuracy",
            error_y="Standard deviation",
            range_y=[0, 1],
            height=430,
        ),
        use_container_width=True,
    )

    if failures:
        with st.expander("Models not completed"):
            for failure in failures:
                st.write(failure)
else:
    st.caption("The comparison is executed only when requested to keep the application responsive.")
