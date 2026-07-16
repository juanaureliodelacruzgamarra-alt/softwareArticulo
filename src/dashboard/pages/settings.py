"""Pagina: configuracion (tema, idioma, acerca de)."""

from __future__ import annotations

import streamlit as st
from src.i18n import t, get_lang


def render(comparativa: dict, validacion: dict):
    st.title(t("settings.title"))

    st.subheader(t("settings.theme_title"))
    current = st.session_state.get("theme", "light")
    st.info(t("settings.current_theme", theme=current))

    target = t("sidebar.dark_mode") if current == "light" else t("sidebar.light_mode")

    if st.button(t("settings.toggle_btn", target=target), use_container_width=True):
        st.session_state.theme = "dark" if current == "light" else "light"
        st.rerun()

    st.caption(t("settings.light_desc") if current == "light" else t("settings.dark_desc"))

    st.markdown("---")
    st.subheader(t("settings.about"))
    st.markdown(t("settings.about_text"))
