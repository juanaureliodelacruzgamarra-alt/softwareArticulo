"""Pagina: pronostico interactivo con selector de horizonte."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from src.i18n import t
from ..components.charts import forecast_chart
from ...pipeline.orquestador import _forecast_multi_step


def render(comparativa: dict, validacion: dict, modelo_ganador=None, df_serie=None):
    st.title(t("forecast.title"))
    st.caption(t("forecast.subtitle"))

    if not comparativa or not validacion:
        st.warning(t("common.no_data"))
        return

    ranking = validacion.get("ranking_unificado", [])
    if not ranking:
        st.warning(t("common.no_data"))
        return

    ganador_row = ranking[0]
    mae = ganador_row.get("mae", 0)
    st.info(t("forecast.mae_note", mae=mae))

    dias = st.slider(t("forecast.horizon_label"), min_value=7, max_value=30, value=7, step=1)
    forecast = _forecast_multi_step(modelo_ganador, df_serie, dias=dias)
    df_display = df_serie.tail(60)

    fig = forecast_chart(df_display, forecast, title=t("forecast.chart_title", dias=dias),
                         hist_label=t("charts.historic"), fc_label=t("charts.forecast"),
                         date_axis=t("charts.date_axis"), kg_axis=t("charts.kg_axis"))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander(t("forecast.table_expander")):
        st.dataframe(pd.DataFrame(forecast), use_container_width=True, hide_index=True)
