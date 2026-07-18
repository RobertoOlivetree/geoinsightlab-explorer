from __future__ import annotations
import streamlit as st


def configure_page(title: str, icon: str = "🌍") -> None:
    st.set_page_config(page_title=f"{title} | GEOInsightLab", page_icon=icon, layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 3rem;}
        h1, h2, h3 {letter-spacing: -0.02em;}
        [data-testid="stMetric"] {background:#f7f4fa;border:1px solid #e7dfef;padding:12px;border-radius:10px;}
        .small-note {font-size:.88rem;color:#666;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_intro(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def parish_filter(df, key: str):
    options = sorted(df["designacao_simplificada"].dropna().astype(str).unique())
    return st.multiselect("Freguesias", options, default=[], placeholder="Todas", key=key)
