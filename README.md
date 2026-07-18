# GEOInsightLab

GEOInsightLab is the interactive scientific platform associated with the
doctoral thesis **Data Science in Spatial Literacy**.

## Main file

Streamlit Community Cloud must use:

```text
streamlit_app.py
```

## Connected dataset

The repository includes:

```text
data/porto_spatial_explorer.parquet
```

The dataset contains 31,873 Porto building records and 27 variables.

## Modules

- Home
- Data Exploration
- Spatial Clustering
- Explainable AI
- 15-Minute City
- Supervised Learning
- Urban Attractiveness
- Spatial Diagnostics
- Methodology
- About

## Local installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Scientific scope

The application distinguishes between:

1. analyses directly supported by stored project outputs; and
2. interactive exploratory reconstructions based on available variables.

It does not present reconstructed outputs as the final validated thesis results.
