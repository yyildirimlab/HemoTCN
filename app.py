# -*- coding: utf-8 -*-
"""
HemoTCN — Streamlit GUI entry point.
Launch with:  streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

_REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO))

st.set_page_config(
    page_title="HemoTCN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme init ────────────────────────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"

# ── Inject CSS ────────────────────────────────────────────────────────────────
from components.style import inject_css, get_theme
inject_css()

# ── Sidebar ───────────────────────────────────────────────────────────────────
t = get_theme()

st.sidebar.markdown(
    f'<h1 style="font-size:1.6rem; font-weight:700; '
    f'color:{t["accent"]}; margin-bottom:0.1rem;">HemoTCN</h1>',
    unsafe_allow_html=True,
)
st.sidebar.caption("Hemodynamic correction for widefield imaging")
st.sidebar.markdown("---")

PAGES = {
    "Run Hemodynamic Correction": "app/pages/01_correct.py",
    "Evaluate Correction Quality": "app/pages/02_evaluate.py",
    "Fine-Tune on Your Data":      "app/pages/03_finetune.py",
    "Train a New Model":           "app/pages/04_train.py",
    "Model Library":               "app/pages/05_models.py",
}

selection = st.sidebar.radio(
    "nav",
    list(PAGES.keys()),
    label_visibility="collapsed",
    key="main_nav",
)

st.sidebar.markdown("---")

# ── Theme toggle ──────────────────────────────────────────────────────────────
current_theme = st.session_state.get("theme", "dark")
toggle_label  = "Switch to Light Mode" if current_theme == "dark" else "Switch to Dark Mode"

if st.sidebar.button(toggle_label, key="theme_toggle"):
    st.session_state["theme"] = "light" if current_theme == "dark" else "dark"
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("v0.1.0 · Creator: Tenesha Connor")

# ── Route to page ─────────────────────────────────────────────────────────────
page_file = _REPO / PAGES[selection]
with open(page_file, encoding="utf-8") as f:
    source = f.read()

exec(
    compile(source, str(page_file), "exec"),
    {"__file__": str(page_file), "__name__": "__main__"},
)
