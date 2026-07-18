import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix

from utils.data_loader import CLUSTER_COLUMNS, MODEL_FEATURES, clean_model_frame, load_default_data
from utils.modeling import fit_cluster_explainer
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "Explainable Artificial Intelligence",
    "Transparent explanation of stored cluster assignments.",
)

df = load_default_data()
method = st.sidebar.selectbox("Cluster target", list(CLUSTER_COLUMNS))
target = CLUSTER_COLUMNS[method]
model_name = st.sidebar.radio("Explanation model", ["Decision Tree", "Random Forest"])

scientific_note(
    "In accordance with the thesis workflow, cluster explanations use "
    "Decision Tree and Random Forest models. This page trains a transparent "
    "surrogate classifier on the connected dataset."
)

model_df = clean_model_frame(df, target)
features = [c for c in MODEL_FEATURES if c in model_df.columns]
X = model_df[features]
y = model_df[target].astype(str)

with st.spinner("Training explanation model…"):
    model, X_test, y_test, pred, importance = fit_cluster_explainer(
        X, y, model_name
    )

accuracy = accuracy_score(y_test, pred)
c1, c2, c3 = st.columns(3)
c1.metric("Model", model_name)
c2.metric("Test observations", f"{len(X_test):,}")
c3.metric("Accuracy", f"{accuracy:.3f}")

st.subheader("Global feature importance")
st.plotly_chart(
    px.bar(
        importance.head(12).sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Variables used to reproduce cluster assignments",
    ),
    use_container_width=True,
)

st.subheader("Confusion matrix")
labels = sorted(y_test.unique().tolist())
cm = confusion_matrix(y_test, pred, labels=labels)
st.plotly_chart(
    px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        labels={"x": "Predicted cluster", "y": "Observed cluster"},
        title=f"{model_name} confusion matrix",
    ),
    use_container_width=True,
)

st.subheader("Individual prediction")
row_index = st.slider("Observation in the test sample", 0, len(X_test) - 1, 0)
row = X_test.iloc[[row_index]]
prediction = model.predict(row)[0]
probabilities = model.predict_proba(row)[0]
pcols = model.named_steps["model"].classes_
prob_df = {"Cluster": pcols, "Probability": probabilities}
st.write(f"Predicted cluster: **{prediction}**")
st.dataframe(row.T.rename(columns={row.index[0]: "Value"}), use_container_width=True)
st.plotly_chart(
    px.bar(prob_df, x="Cluster", y="Probability", title="Prediction probabilities"),
    use_container_width=True,
)
