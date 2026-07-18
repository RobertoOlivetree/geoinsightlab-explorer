import streamlit as st

def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1450px;
            padding-top: 1.7rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(128,128,128,.20);
        }
        .hero {
            padding: 2.2rem 2.4rem;
            border: 1px solid rgba(128,128,128,.22);
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(33,150,243,.10), rgba(46,139,87,.10));
            margin-bottom: 1.5rem;
        }
        .card {
            padding: 1rem 1.1rem;
            border: 1px solid rgba(128,128,128,.22);
            border-radius: 14px;
            min-height: 145px;
            margin-bottom: .8rem;
        }
        .note {
            padding: .9rem 1rem;
            border-left: 4px solid #2E8B57;
            background: rgba(46,139,87,.08);
            border-radius: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)

def scientific_note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)
