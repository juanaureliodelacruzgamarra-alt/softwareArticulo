"""Pagina: descarga de reportes."""

from __future__ import annotations

from pathlib import Path
import streamlit as st
from src.i18n import t


def render(comparativa: dict, validacion: dict):
    st.title(t("reportes.title"))
    st.caption(t("reportes.subtitle"))

    reports_dir = Path("reports_output")
    col1, col2, col3 = st.columns(3)

    with col1:
        xlsx_path = reports_dir / "resultados.xlsx"
        if xlsx_path.exists():
            with open(xlsx_path, "rb") as f:
                st.download_button(
                    f"📊 {t('reportes.excel')}", f.read(),
                    file_name="resultados.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True)
            st.caption(t("reportes.excel_desc"))
            st.metric(t("reportes.size_label"), f"{xlsx_path.stat().st_size / 1024:.0f} KB")
        else:
            st.button(f"📊 {t('reportes.excel')} {t('reportes.not_generated')}",
                      disabled=True, use_container_width=True)
            st.caption(t("reportes.no_file"))

    with col2:
        docx_path = reports_dir / "resultados.docx"
        if docx_path.exists():
            with open(docx_path, "rb") as f:
                st.download_button(
                    f"📝 {t('reportes.word')}", f.read(),
                    file_name="resultados.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True)
            st.caption(t("reportes.word_desc"))
            st.metric(t("reportes.size_label"), f"{docx_path.stat().st_size / 1024:.0f} KB")
        else:
            st.button(f"📝 {t('reportes.word')} {t('reportes.not_generated')}",
                      disabled=True, use_container_width=True)
            st.caption(t("reportes.no_file"))

    with col3:
        pdf_path = reports_dir / "resultados.pdf"
        if pdf_path.exists():
            with open(pdf_path, "rb") as f:
                st.download_button(
                    f"📄 {t('reportes.pdf')}", f.read(),
                    file_name="resultados.pdf",
                    mime="application/pdf", use_container_width=True)
            st.caption(t("reportes.pdf_desc"))
            st.metric(t("reportes.size_label"), f"{pdf_path.stat().st_size / 1024:.0f} KB")
        else:
            st.button(f"📄 {t('reportes.pdf')} {t('reportes.not_generated')}",
                      disabled=True, use_container_width=True)
            st.caption(t("reportes.no_file"))

    st.markdown("---")
    st.subheader(t("reportes.preview_title"))
    st.markdown(t("reportes.preview_content"))
    st.caption(t("reportes.regenerate"))
