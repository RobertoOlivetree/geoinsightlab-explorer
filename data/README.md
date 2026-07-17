# GEOInsightLab Spatial Data Explorer

Interactive Streamlit application for exploring building-level spatial research outputs for Porto, Portugal.

## Main modules

- Home dashboard
- Map Explorer
- Building Explorer
- Statistics
- Cluster Explorer
- Relationships
- About

## Data

The application reads:

```text
data/porto_spatial_explorer.parquet
```

The file contains pre-processed research outputs and is loaded with `fastparquet`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
