"""Pagina de inicio: resumen ejecutivo con el modelo ganador."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from src.i18n import t


def render(comparativa: dict, validacion: dict):
    st.title(t("home.title"))
    st.caption(t("home.subtitle"))

    if not validacion:
        st.warning(t("common.no_data"))
        return

    ganador = validacion.get("ganador", {})
    ranking = validacion.get("ranking_unificado", [])

    st.markdown("---")
    st.subheader(t("home.winner"))

    ganador_row = ranking[0] if ranking else {}
    cols = st.columns(5)
    with cols[0]: st.metric(t("home.school"), ganador.get("escuela", "-"))
    with cols[1]: st.metric(t("home.family"), ganador.get("familia", "-"))
    with cols[2]: st.metric(t("home.r2_score"), f"{ganador_row.get('r2', 0):.4f}")
    with cols[3]: st.metric(t("home.mae"), f"{ganador_row.get('mae', 0):.2f}")
    with cols[4]: st.metric(t("home.total_models"), str(len(ranking)))

    st.markdown(f"**{ganador.get('nombre', '-')}** — Score: {ganador.get('score', '-')}")

    st.markdown("---")
    st.subheader(t("home.rank_title"))
    top5 = ranking[:5]
    rows = [{"#": r["posicion"], t("comparativa.col_model"): r["nombre"],
             t("comparativa.col_school"): r["escuela"], t("home.mae"): r["mae"],
             t("home.rmse"): r["rmse"], "R2": r["r2"],
             t("comparativa.col_score"): r["score_compuesto"]}
            for r in top5]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader(t("home.dataset_title"))
    ds = validacion.get("dataset", {})
    st.markdown(
        f"- {t('home.dataset_source')}\n"
        f"- {t('home.dataset_series')}\n"
        f"- {t('home.total_days')}: {ds.get('n_total', '?')} | "
        f"{t('home.train_label')}: {ds.get('n_train', '?')} | "
        f"{t('home.test_label')}: {ds.get('n_test', '?')}\n"
        f"- {t('home.range_label')}: {ds.get('fecha_inicio', '?')} -> {ds.get('fecha_fin', '?')}\n"
        f"- {t('home.validation_duration')}: {validacion.get('duracion_total_ms', 0)/1000:.1f} {t('common.seconds')}"
    )
