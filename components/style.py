# -*- coding: utf-8 -*-
"""
components/style.py
====================
HemoTCN visual theme — dark default, light mode toggle.
"""

import streamlit as st

# ── Palettes ──────────────────────────────────────────────────────────────────

DARK = {
    "bg":           "#0F172A",
    "surface":      "#1E293B",
    "surface2":     "#273449",
    "border":       "#334155",
    "text":         "#F1F5F9",
    "text_muted":   "#94A3B8",
    "accent":       "#38BDB8",
    "accent_dim":   "rgba(56,189,184,0.12)",
    "positive":     "#10B981",
    "warning":      "#F59E0B",
    "danger":       "#EF4444",
    "plotly":       "plotly_dark",
    "sidebar_bg":   "#0A1628",
}

LIGHT = {
    "bg":           "#F8FAFC",
    "surface":      "#FFFFFF",
    "surface2":     "#F1F5F9",
    "border":       "#CBD5E1",
    "text":         "#0F172A",
    "text_muted":   "#64748B",
    "accent":       "#0D9488",
    "accent_dim":   "rgba(13,148,136,0.10)",
    "positive":     "#059669",
    "warning":      "#D97706",
    "danger":       "#DC2626",
    "plotly":       "plotly_white",
    "sidebar_bg":   "#E2E8F0",
}


def get_theme() -> dict:
    if st.session_state.get("theme", "dark") == "light":
        return LIGHT
    return DARK


def inject_css():
    t = get_theme()
    st.markdown(f"""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Global ── */
html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif !important;
}}

/* ── App background ── */
.stApp {{
    background-color: {t['bg']} !important;
    color: {t['text']} !important;
}}

/* ══════════════════════════════════════════
   SIDEBAR  — careful: no wildcard * rule
   ══════════════════════════════════════════ */
[data-testid="stSidebar"] > div:first-child {{
    background-color: {t['sidebar_bg']} !important;
    border-right: 1px solid {t['border']} !important;
}}

/* Sidebar plain text, paragraphs, captions */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] caption {{
    color: {t['text']} !important;
}}

/* Sidebar title (rendered via st.markdown h1) */
[data-testid="stSidebar"] h1 {{
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: {t['accent']} !important;
    padding-top: 0.4rem !important;
    margin-bottom: 0 !important;
}}

/* Caption under title */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    font-size: 0.78rem !important;
    color: {t['text_muted']} !important;
    line-height: 1.4 !important;
}}

/* ── Sidebar nav radio ── */

/* The outer label wrapper — make it a proper block with padding */
[data-testid="stSidebar"] [role="radiogroup"] label {{
    display: flex !important;
    align-items: center !important;
    font-size: 1.0rem !important;
    font-weight: 500 !important;
    padding: 0.55rem 0.8rem !important;
    border-radius: 6px !important;
    margin-bottom: 2px !important;
    cursor: pointer !important;
    transition: background 0.15s ease !important;
    color: {t['text']} !important;
    background: transparent !important;
    border-left: 3px solid transparent !important;
}}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
    background: {t['accent_dim']} !important;
}}

/* Active nav item — target the label whose radio input is checked */
[data-testid="stSidebar"] [role="radiogroup"] input[type="radio"]:checked + * label,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: {t['accent_dim']} !important;
    border-left: 3px solid {t['accent']} !important;
    color: {t['accent']} !important;
    font-weight: 600 !important;
}}

/* Hide the actual radio circle dot — but NOT the text */
[data-testid="stSidebar"] [role="radiogroup"] [data-testid="stWidgetLabel"] {{
    display: none !important;
}}

/* Make sure the text span inside the label is always visible */
[data-testid="stSidebar"] [role="radiogroup"] label p,
[data-testid="stSidebar"] [role="radiogroup"] label span {{
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    visibility: visible !important;
    opacity: 1 !important;
}}

/* Theme toggle button */
[data-testid="stSidebar"] [data-testid="stButton"] button {{
    width: 100% !important;
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    border-radius: 6px !important;
    padding: 0.4rem 0.75rem !important;
    margin-top: 0.25rem !important;
}}

/* Version caption at bottom */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]:last-child p {{
    font-size: 0.73rem !important;
    color: {t['text_muted']} !important;
}}

/* ══════════════════════════════════════════
   MAIN CONTENT
   ══════════════════════════════════════════ */
.block-container {{
    padding: 2rem 2.5rem !important;
    max-width: 1400px !important;
}}

/* Headings */
h1 {{
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: {t['text']} !important;
    margin-bottom: 0.25rem !important;
}}
h2, h3 {{
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: {t['text']} !important;
    margin-top: 1.25rem !important;
}}
h4 {{
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: {t['text_muted']} !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin-top: 1.5rem !important;
}}

/* Body text */
p, li, span {{
    color: {t['text']} !important;
}}

/* Dividers */
hr {{
    border-color: {t['border']} !important;
    margin: 1rem 0 !important;
}}

/* ── Inputs ── */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 6px !important;
    color: {t['text']} !important;
    font-size: 0.92rem !important;
}}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {{
    border-color: {t['accent']} !important;
    box-shadow: 0 0 0 2px {t['accent_dim']} !important;
    outline: none !important;
}}

/* ── Labels ── */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {{
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: {t['text_muted']} !important;
}}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {{
    background: {t['surface']} !important;
    border-color: {t['border']} !important;
    color: {t['text']} !important;
    font-size: 0.92rem !important;
}}

/* ── Radio (main content, not sidebar) ── */
.main [role="radiogroup"] label {{
    font-size: 0.92rem !important;
    color: {t['text']} !important;
}}

/* ── Buttons (main) ── */
.main [data-testid="stButton"] button[kind="primary"],
.main [data-testid="stButton"] button[data-testid="baseButton-primary"] {{
    background-color: {t['accent']} !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    border-radius: 6px !important;
    padding: 0.45rem 1.25rem !important;
}}
.main [data-testid="stButton"] button[kind="primary"]:hover {{
    opacity: 0.88 !important;
}}
.main [data-testid="stButton"] button[kind="secondary"] {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text']} !important;
    font-size: 0.92rem !important;
    border-radius: 6px !important;
}}

/* ── Metric cards ── */
[data-testid="stMetric"] {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
    padding: 1rem 1.25rem !important;
}}
[data-testid="stMetricLabel"] p {{
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: {t['text_muted']} !important;
}}
[data-testid="stMetricValue"] div {{
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: {t['text']} !important;
}}

/* ── Alerts ── */
[data-testid="stAlert"] {{
    border-radius: 6px !important;
    font-size: 0.88rem !important;
}}

/* ── Expander ── */
[data-testid="stExpander"] {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
}}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tab"] {{
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 1rem !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
    color: {t['accent']} !important;
    border-bottom: 2px solid {t['accent']} !important;
}}

/* ── DataFrame ── */
[data-testid="stDataFrame"] {{
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {{
    background-color: {t['accent']} !important;
}}

/* ── Caption ── */
[data-testid="stCaptionContainer"] p {{
    font-size: 0.80rem !important;
    color: {t['text_muted']} !important;
}}

/* ── Code blocks ── */
code, pre {{
    background: {t['surface2']} !important;
    border-radius: 4px !important;
    font-size: 0.82rem !important;
    color: {t['text']} !important;
}}
</style>
""", unsafe_allow_html=True)


def section_header(title: str, subtitle: str = ""):
    t = get_theme()
    sub = (
        f'<p style="margin:0.2rem 0 0 0; font-size:0.88rem; color:{t["text_muted"]};">'
        f'{subtitle}</p>'
    ) if subtitle else ""
    st.markdown(f"""
<div style="margin-bottom:1.5rem;">
  <h1 style="margin:0; font-size:1.6rem; font-weight:700; color:{t['text']};">{title}</h1>
  {sub}
</div>
""", unsafe_allow_html=True)


def step_label(n: int, text: str):
    t = get_theme()
    st.markdown(f"""
<div style="display:flex; align-items:center; gap:0.6rem; margin:1.4rem 0 0.6rem 0;">
  <div style="background:{t['accent']}; color:#fff; border-radius:50%;
       width:26px; height:26px; display:flex; align-items:center;
       justify-content:center; font-size:0.8rem; font-weight:700;
       flex-shrink:0; line-height:1;">{n}</div>
  <span style="font-size:0.97rem; font-weight:600; color:{t['text']};">{text}</span>
</div>
""", unsafe_allow_html=True)


def card_begin():
    t = get_theme()
    st.markdown(
        f'<div style="background:{t["surface"]}; border:1px solid {t["border"]}; '
        f'border-radius:10px; padding:1.25rem; margin-bottom:1rem;">',
        unsafe_allow_html=True,
    )


def card_end():
    st.markdown("</div>", unsafe_allow_html=True)
