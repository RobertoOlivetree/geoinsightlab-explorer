import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from utils.ui import configure_page, page_intro, parish_filter
from utils.loaders import load_data, filter_data, SERVICE_COLUMNS, CLUSTER_COLUMNS

configure_page("Model Performance", "⚖️")
page_intro("Model Performance", "Compare supervised models that reproduce a selected cluster solution.")
df=load_data(); parishes=parish_filter(df,"perf_parishes"); view=filter_data(df,parishes)
target=CLUSTER_COLUMNS[st.selectbox("Target clustering",list(CLUSTER_COLUMNS))]
features=st.multiselect("Predictors",["numero_servicos_proximos","distancia_media_servicos","pop_total","pop_64_mais",*SERVICE_COLUMNS],default=["numero_servicos_proximos","distancia_media_servicos",*SERVICE_COLUMNS])
if st.button("Compare models",type="primary") and len(features)>=2:
    clean=view[[target,*features]].dropna()
    if len(clean)>12000: clean=clean.sample(12000,random_state=42)
    X=clean[features]; y=clean[target].astype(str)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    models={"Decision Tree":DecisionTreeClassifier(max_depth=5,min_samples_leaf=30,random_state=42),"Random Forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=5,n_jobs=-1,random_state=42,class_weight="balanced"),"Gradient Boosting":HistGradientBoostingClassifier(max_iter=180,random_state=42)}
    rows=[]
    with st.spinner("Cross-validating models…"):
        for name,model in models.items():
            scores=cross_val_score(model,X,y,cv=cv,scoring="accuracy",n_jobs=-1)
            rows.append({"Model":name,"Mean accuracy":scores.mean(),"Standard deviation":scores.std()})
    results=pd.DataFrame(rows).sort_values("Mean accuracy",ascending=False)
    st.dataframe(results,use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(results,x="Model",y="Mean accuracy",error_y="Standard deviation",range_y=[0,1],height=430),use_container_width=True)
else:
    st.caption("The comparison is executed only when requested to keep the application responsive.")
