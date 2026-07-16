"""Pagina: tabla comparativa de los 12 modelos + grafico de scores."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from src.i18n import t
from ..components.charts import scores_bar_chart


def render(comparativa: dict, validacion: dict):
    st.title(t("comparativa.title"))
    st.caption(t("comparativa.subtitle"))

    ranking = validacion.get("ranking_unificado", [])
    if not ranking:
        st.warning(t("common.no_data"))
        return

    rows = []
    for r in ranking:
        extra = r.get("metricas_extra", {})
        rows.append({
            t("comparativa.col_pos"): r["posicion"],
            t("comparativa.col_model"): r["nombre"],
            t("comparativa.col_school"): r["escuela"][:3].upper(),
            t("comparativa.col_family"): r["familia"],
            t("comparativa.col_mae"): r["mae"],
            t("comparativa.col_rmse"): r["rmse"],
            t("comparativa.col_r2"): r["r2"],
            t("comparativa.col_mape"): r["mape_pct"],
            t("comparativa.col_mase"): extra.get("mase", ""),
            t("comparativa.col_theil"): extra.get("theil_u", ""),
            t("comparativa.col_score"): r["score_compuesto"],
        })

    df = pd.DataFrame(rows)
    def _h(row):
        return ["background-color: #D1FAE5"] * len(row) if row.name == 0 else [""] * len(row)
    st.dataframe(df.style.apply(_h, axis=1), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader(t("comparativa.chart_title"))
    fig = scores_bar_chart(ranking,
        title=t("charts.scores_title"),
        score_label=t("charts.score_compound"),
        score_axis=t("charts.score_axis"))
    st.plotly_chart(fig, use_container_width=True)
