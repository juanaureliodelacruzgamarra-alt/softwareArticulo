"""Pagina: validacion estadistica."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from src.i18n import t
from ..components.charts import cv_mae_chart


def render(comparativa: dict, validacion: dict):
    st.title(t("validacion.title"))
    st.caption(t("validacion.subtitle"))

    if not validacion:
        st.warning(t("common.no_data"))
        return

    st.markdown("---")
    st.subheader(t("validacion.cv_title"))
    st.caption(t("validacion.cv_method"))

    cv = validacion.get("cross_validation", {}).get("por_modelo", {})
    if cv:
        rows = [{"Modelo": n, "MAE mean": s["mae_mean"], "MAE std": s["mae_std"],
                 "RMSE mean": s["rmse_mean"], "RMSE std": s["rmse_std"],
                 "R2 mean": s["r2_mean"], "R2 std": s["r2_std"], "Folds": s["n_folds"]}
                for n, s in cv.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.plotly_chart(cv_mae_chart(cv,
            title=t("charts.cv_title"), yaxis_title=t("charts.cv_mae_axis")), use_container_width=True)

    st.markdown("---")
    st.subheader(t("validacion.tests_title"))
    tests = validacion.get("tests_estadisticos", {})
    tab1, tab2, tab3 = st.tabs([
        t("validacion.tab_serie"), t("validacion.tab_residuos"), t("validacion.tab_dm"),
    ])

    with tab1:
        for tt in tests.get("serie_original", []):
            c1, c2, c3 = st.columns(3)
            c1.metric(t("validacion.estadistico"), tt.get("estadistico", "?"))
            c2.metric(t("validacion.p_valor"), str(tt.get("p_valor", "?")))
            c3.metric(t("validacion.conclusion"), tt.get("conclusion", "?"))
            st.caption(tt.get("interpretacion", ""))
            st.markdown("---")

    with tab2:
        for tt in tests.get("residuos_ganador", []):
            c1, c2, c3 = st.columns(3)
            c1.metric(t("validacion.estadistico"), tt.get("estadistico", "?"))
            c2.metric(t("validacion.p_valor"), str(tt.get("p_valor", "?")))
            c3.metric(t("validacion.conclusion"), tt.get("conclusion", "?"))
            st.caption(tt.get("interpretacion", ""))
            st.markdown("---")

    with tab3:
        for tt in tests.get("diebold_mariano", []):
            st.markdown(f"**{tt.get('nombre', '?')}**: p = {tt.get('p_valor', '?')} -> {tt.get('conclusion', '?')}")
            st.caption(tt.get("interpretacion", ""))
            st.markdown("---")

    st.markdown("---")
    st.subheader(t("validacion.residuos_title"))
    res = validacion.get("residuos_ganador", {})
    if res:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(t("validacion.media"), res.get("media", "?"))
        c2.metric(t("validacion.std"), res.get("std", "?"))
        c3.metric(t("validacion.min"), res.get("min", "?"))
        c4.metric(t("validacion.max"), res.get("max", "?"))
