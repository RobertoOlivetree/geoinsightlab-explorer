import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

from utils.data_loader import CLUSTER_COLUMNS, MODEL_FEATURES, clean_model_frame, load_default_data
from utils.modeling import fit_cluster_explainer
from utils.theme import apply_theme, header, scientific_note

apply_theme()
header(
    "Supervised Learning",
    "Validation of predictive models used to reproduce stored analytical classes.",
)

df = load_default_data()
target_label = st.sidebar.selectbox("Prediction target", list(CLUSTER_COLUMNS))
target = CLUSTER_COLUMNS[target_label]
model_name = st.sidebar.selectbox("Model", ["Decision Tree", "Random Forest"])

scientific_note(
    "The connected dataset does not contain a separate supervised target from "
    "the final thesis model. Therefore, this reproducible module predicts the "
    "stored cluster classes and clearly reports that scope."
)

model_df = clean_model_frame(df, target)
features = [c for c in MODEL_FEATURES if c in model_df.columns]
X = model_df[features]
y = model_df[target].astype(str)

model, X_test, y_test, pred, importance = fit_cluster_explainer(X, y, model_name)
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
macro = report["macro avg"]
weighted = report["weighted avg"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{report['accuracy']:.3f}")
c2.metric("Macro precision", f"{macro['precision']:.3f}")
c3.metric("Macro recall", f"{macro['recall']:.3f}")
c4.metric("Macro F1", f"{macro['f1-score']:.3f}")

labels = sorted(y_test.unique().tolist())
cm = confusion_matrix(y_test, pred, labels=labels)
st.plotly_chart(
    px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        labels={"x": "Predicted", "y": "Observed"},
        title="Confusion matrix",
    ),
    use_container_width=True,
)

st.subheader("Detailed classification report")
report_df = (
    __import__("pandas").DataFrame(report).T
    .reset_index()
    .rename(columns={"index": "Class"})
)
st.dataframe(report_df.round(3), use_container_width=True)

st.subheader("Feature importance")
st.plotly_chart(
    px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
    ),
    use_container_width=True,
)
