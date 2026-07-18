import streamlit as st
import pandas as pd
import plotly.express as px
from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, SERVICE_COLUMNS, CLUSTER_COLUMNS
from utils.analysis import train_explainer

configure_page("Explainable AI", "🌳")
page_intro("Explainable Artificial Intelligence", "Train an interpretable surrogate model to explain membership of the stored clustering solutions.")
df=load_data(); parishes=parish_filter(df,"xai_parishes"); view=filter_data(df,parishes)
algorithm=st.selectbox("Cluster solution",list(CLUSTER_COLUMNS)); target=CLUSTER_COLUMNS[algorithm]
model_name=st.radio("Explanatory model",["Decision Tree","Random Forest"],horizontal=True)
features=st.multiselect("Predictors",["numero_servicos_proximos","distancia_media_servicos","pop_total","pop_64_mais",*SERVICE_COLUMNS],default=["numero_servicos_proximos","distancia_media_servicos",*SERVICE_COLUMNS])
if len(features)<2: st.warning("Select at least two predictors.")
elif st.button("Train explanatory model",type="primary"):
    with st.spinner("Training and validating…"):
        model,accuracy,report,importance,clean=train_explainer(view,target,features,model_name)
    st.session_state["xai_bundle"]=(model,clean,target,features)
    st.metric("Test accuracy",f"{accuracy:.3f}")
    left,right=st.columns([1,1.2]); left.plotly_chart(px.bar(importance.sort_values("Importance"),x="Importance",y="Variable",orientation="h",height=450),use_container_width=True); right.dataframe(report,use_container_width=True)

if "xai_bundle" in st.session_state:
    model,clean,target,features=st.session_state["xai_bundle"]
    st.markdown("### Explain one building")
    idx=st.selectbox("Building row",clean.index[:5000],format_func=lambda i:f"{i} — OSM {df.loc[i,'osm_id']}")
    row=clean.loc[[idx],features]
    pred=model.predict(row)[0]
    probs=model.predict_proba(row)[0]
    classes=model.classes_
    st.success(f"Predicted cluster: {pred} | Stored cluster: {clean.loc[idx,target]}")
    st.plotly_chart(px.bar(pd.DataFrame({"Cluster":classes,"Probability":probs}),x="Cluster",y="Probability",height=350),use_container_width=True)
    st.dataframe(row.T.rename(columns={idx:"Value"}),use_container_width=True)
    if model_name=="Random Forest":
        try:
            import shap
            explainer=shap.TreeExplainer(model)
            values=explainer.shap_values(row)
            class_pos=list(classes).index(pred)
            if isinstance(values,list): vals=values[class_pos][0]
            else:
                arr=values.values if hasattr(values,"values") else values
                vals=arr[0,:,class_pos] if arr.ndim==3 else arr[0]
            local=pd.DataFrame({"Variable":features,"SHAP contribution":vals,"Value":row.iloc[0].values}).sort_values("SHAP contribution")
            st.plotly_chart(px.bar(local,x="SHAP contribution",y="Variable",orientation="h",hover_data=["Value"],height=480),use_container_width=True)
        except Exception as exc:
            st.info(f"SHAP explanation unavailable in this environment: {exc}")
