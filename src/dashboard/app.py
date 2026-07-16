"""Dashboard interactivo de comparativa de modelos de forecasting.

Entry point: streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is importable
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from src.dashboard.components.theme import inject_theme
from src.dashboard.components.sidebar import render_sidebar
from src.i18n import t

# ── Page config (must be first st. call) ──────────────────
st.set_page_config(
    page_title="Forecast Benchmark",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Init session state ────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "light"

# ── Inject CSS for current theme ──────────────────────────
inject_theme()

# ── Sidebar navigation ────────────────────────────────────
page = render_sidebar()

# ── Cached data loading ───────────────────────────────────
@st.cache_data(show_spinner=True, ttl=3600)
def _load_comparativa():
    from src.pipeline.dataset import construir_dataset
    from src.pipeline.orquestador import generar_comparativa
    split = construir_dataset("data/dataset_publico.csv")
    return generar_comparativa(split)


@st.cache_data(show_spinner=True, ttl=3600)
def _load_validacion():
    from src.pipeline.dataset import construir_dataset
    from src.pipeline.validacion import generar_validacion
    split = construir_dataset("data/dataset_publico.csv")
    return generar_validacion(split)


@st.cache_data(show_spinner=False, ttl=3600)
def _load_serie_completa():
    """Carga la serie historica completa (fecha, kg) para el forecast."""
    from src.pipeline.dataset import _leer_csv, _rellenar_dias
    df_raw = _leer_csv("data/dataset_publico.csv")
    return _rellenar_dias(df_raw)[["fecha", "kg"]]


@st.cache_resource(show_spinner=False, ttl=3600)
def _load_modelo_ganador():
    """Entrena los 4 modelos ML una sola vez y devuelve el ganador entrenado.
    Usa @st.cache_resource porque el objeto scikit-learn no es serializable
    con @st.cache_data (usa pickle internamente)."""
    from src.pipeline.dataset import construir_dataset
    from src.pipeline.modelos import entrenar_todos, rankear
    split = construir_dataset("data/dataset_publico.csv")
    resultados = entrenar_todos(
        split.X_train, split.y_train, split.X_test, split.y_test,
    )
    return rankear(resultados)[0].modelo_entrenado


# ── Load data (lazy: only on first access, cached for 1h) ─
comparativa = None
validacion = None
modelo_ganador = None
df_serie = None

data_needed_pages = {
    "home", "comparativa", "forecast", "validacion", "eda", "reportes",
}

if page in data_needed_pages:
    with st.spinner(t("common.loading")):
        comparativa = _load_comparativa()
        validacion = _load_validacion()

# Forecast page also needs the raw trained model
if page == "forecast":
    df_serie = _load_serie_completa()
    modelo_ganador = _load_modelo_ganador()

# ── Route to page ─────────────────────────────────────────
if page == "home":
    from src.dashboard.pages.home import render
    render(comparativa, validacion)

elif page == "comparativa":
    from src.dashboard.pages.comparativa import render
    render(comparativa, validacion)

elif page == "forecast":
    from src.dashboard.pages.forecast import render
    render(comparativa, validacion, modelo_ganador, df_serie)

elif page == "validacion":
    from src.dashboard.pages.validacion import render
    render(comparativa, validacion)

elif page == "eda":
    from src.dashboard.pages.eda import render
    render(comparativa, validacion)

elif page == "reportes":
    from src.dashboard.pages.reportes import render
    render(comparativa, validacion)

elif page == "settings":
    from src.dashboard.pages.settings import render
    render(comparativa, validacion)

# ── Chat de ayuda (persistente en sidebar) ───────
from src.dashboard.components.chat import render_chat
render_chat(comparativa, validacion)
