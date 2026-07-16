"""Inyeccion CSS para modo claro/oscuro con paleta verde #059669.

Usa st.session_state.theme (light|dark) para alternar variables CSS.
Los colores se definen como custom properties en :root.
"""

from __future__ import annotations

import streamlit as st

# ── Paleta ─────────────────────────────────────────────────────
LIGHT = {
    "bg": "#FFFFFF",
    "bg_secondary": "#F0FDF4",
    "text": "#1F2937",
    "text_secondary": "#6B7280",
    "accent": "#059669",
    "accent_hover": "#047857",
    "border": "#D1D5DB",
    "card_bg": "#F9FAFB",
    "header_bg": "#059669",
    "header_text": "#FFFFFF",
}

DARK = {
    "bg": "#0F172A",
    "bg_secondary": "#1E293B",
    "text": "#E2E8F0",
    "text_secondary": "#94A3B8",
    "accent": "#10B981",
    "accent_hover": "#34D399",
    "border": "#334155",
    "card_bg": "#1E293B",
    "header_bg": "#065F46",
    "header_text": "#ECFDF5",
}

CSS_TEMPLATE = """
<style>
:root {{
    --bg: {bg};
    --bg-secondary: {bg_secondary};
    --text: {text};
    --text-secondary: {text_secondary};
    --accent: {accent};
    --accent-hover: {accent_hover};
    --border: {border};
    --card-bg: {card_bg};
    --header-bg: {header_bg};
    --header-text: {header_text};
}}

/* Override Streamlit's main container */
.stApp {{
    background-color: var(--bg);
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background-color: var(--bg-secondary);
}}

/* Metric cards */
[data-testid="stMetricValue"] {{
    color: var(--accent);
}}

/* Dataframe header */
[data-testid="stTable"] thead th,
.stDataFrame thead th {{
    background-color: var(--header-bg) !important;
    color: var(--header-text) !important;
}}

/* Buttons */
.stButton > button {{
    background-color: var(--accent);
    color: white;
    border: none;
}}
.stButton > button:hover {{
    background-color: var(--accent-hover);
}}

/* Selectors */
.stSelectbox label, .stSlider label {{
    color: var(--text);
}}

/* Headers */
h1, h2, h3, h4, h5, h6 {{
    color: var(--text) !important;
}}

/* Paragraphs */
p, span, div {{
    color: var(--text);
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    background-color: var(--bg-secondary);
}}
.stTabs [data-baseweb="tab"] {{
    color: var(--text);
}}

/* Expander */
[data-testid="stExpander"] {{
    background-color: var(--card-bg);
    border: 1px solid var(--border);
}}

/* Download button */
.stDownloadButton > button {{
    background-color: var(--accent);
    color: white;
    border: none;
}}
</style>
"""


def get_colors():
    """Devuelve el diccionario de colores activo."""
    theme = st.session_state.get("theme", "light")
    return DARK if theme == "dark" else LIGHT


def inject_theme():
    """Inyecta CSS con las variables de color del tema activo."""
    theme = st.session_state.get("theme", "light")
    colors = DARK if theme == "dark" else LIGHT
    st.markdown(CSS_TEMPLATE.format(**colors), unsafe_allow_html=True)
