"""Sidebar: navegacion, toggle tema, selector idioma."""

from __future__ import annotations

import streamlit as st
from src.i18n import t, get_lang, set_lang


def render_sidebar() -> str:
    """Renderiza la sidebar completa. Devuelve la pagina activa."""

    st.sidebar.markdown(f"## {t('sidebar.brand')}")
    st.sidebar.markdown("---")

    # ── Idioma ───────────────────────────────────────────
    lang = get_lang()
    col_es, col_en = st.sidebar.columns(2)
    if col_es.button("🇪🇸 ES", use_container_width=True,
                      type="primary" if lang == "es" else "secondary"):
        set_lang("es")
        st.rerun()
    if col_en.button("🇬🇧 EN", use_container_width=True,
                      type="primary" if lang == "en" else "secondary"):
        set_lang("en")
        st.rerun()

    st.sidebar.markdown("---")

    # ── Navegacion ─────────────────────────────────────────
    page_keys = ["home", "comparativa", "forecast", "validacion",
                  "eda", "reportes", "settings"]
    page_labels = {k: t(f"sidebar.page_{k}") for k in page_keys}

    page = st.sidebar.radio(
        t("sidebar.navigation"),
        options=page_keys,
        format_func=lambda k: page_labels[k],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")

    # ── Toggle tema claro/oscuro ───────────────────────────
    current_theme = st.session_state.get("theme", "light")
    if current_theme == "light":
        theme_label = t("sidebar.dark_mode")
    else:
        theme_label = t("sidebar.light_mode")

    if st.sidebar.button(theme_label, use_container_width=True):
        st.session_state.theme = "dark" if current_theme == "light" else "light"
        st.rerun()

    return page
