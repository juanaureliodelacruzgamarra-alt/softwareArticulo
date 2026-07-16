"""Pagina: Analisis Exploratorio de Datos."""

from __future__ import annotations

from pathlib import Path
import streamlit as st
from src.i18n import t


def render(comparativa: dict, validacion: dict):
    st.title(t("eda.title"))
    st.caption(t("eda.subtitle"))

    reports_dir = Path("reports_output")
    if not reports_dir.exists():
        st.warning(t("eda.no_files"))
        return

    png_files = sorted(reports_dir.glob("*.png"))
    if not png_files:
        st.warning(t("eda.no_files"))
        return

    st.caption(t("eda.files_found"))

    acf_path = reports_dir / "acf_chart.png"
    if acf_path.exists():
        st.subheader(t("eda.acf_title"))
        st.image(str(acf_path), use_container_width=True)

    scores_path = reports_dir / "scores_chart.png"
    if scores_path.exists():
        st.subheader(t("eda.scores_title"))
        st.image(str(scores_path), use_container_width=True)

    for f in png_files:
        if f.name in ("acf_chart.png", "scores_chart.png"):
            continue
        st.subheader(f.stem.replace("_", " ").title())
        st.image(str(f), use_container_width=True)

    st.caption(t("eda.eda_note"))
