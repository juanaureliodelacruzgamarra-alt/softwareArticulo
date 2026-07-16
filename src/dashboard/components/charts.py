"""Helpers de graficos con estilo unificado. Acepta titulos traducidos."""

from __future__ import annotations

import plotly.graph_objects as go
import pandas as pd
import numpy as np


def scores_bar_chart(ranking: list[dict],
                     title: str = "Scores Comparativos (12 modelos)",
                     score_label: str = "Score Compuesto",
                     score_axis: str = "Score") -> go.Figure:
    """Grafico de barras horizontales con scores de los 12 modelos."""
    df = pd.DataFrame([
        {"Modelo": r["nombre"], "Score": r["score_compuesto"],
         "R2": max(0, r["r2"]), "Escuela": r["escuela"], "Posicion": i + 1}
        for i, r in enumerate(ranking)
    ])

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["Modelo"][::-1], x=df["Score"][::-1],
        orientation="h",
        marker_color=["#059669" if i == 0 else "#A7F3D0" for i in range(len(df))][::-1],
        text=[f"{s:.3f}" for s in df["Score"][::-1]],
        textposition="outside", name=score_label,
    ))
    fig.update_layout(
        title=title, xaxis_title=score_axis,
        height=400, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
    )
    return fig


def forecast_chart(historico: pd.DataFrame, forecast: list[dict],
                   title: str = "Pronostico",
                   hist_label: str = "Historico",
                   fc_label: str = "Pronostico",
                   date_axis: str = "Fecha",
                   kg_axis: str = "kg") -> go.Figure:
    """Grafico de linea: historico + pronostico."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historico["fecha"], y=historico["kg"],
        mode="lines", name=hist_label,
        line=dict(color="#059669", width=1),
    ))

    fechas_fc = [f["fecha"] for f in forecast]
    kg_fc = [f["kg"] for f in forecast]

    fig.add_trace(go.Scatter(
        x=fechas_fc, y=kg_fc,
        mode="lines+markers", name=fc_label,
        line=dict(color="#DC2626", width=2, dash="dash"),
        marker=dict(size=6),
    ))

    if len(historico) > 0:
        ultimo = historico.iloc[-1]
        fig.add_trace(go.Scatter(
            x=[ultimo["fecha"], fechas_fc[0]],
            y=[ultimo["kg"], kg_fc[0]],
            mode="lines",
            line=dict(color="#DC2626", width=1, dash="dot"),
            showlegend=False,
        ))

    fig.update_layout(
        title=title, xaxis_title=date_axis, yaxis_title=kg_axis,
        height=400, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
    )
    return fig


def cv_mae_chart(cv_data: dict,
                 title: str = "MAE en Cross-Validation",
                 yaxis_title: str = "MAE (kg)") -> go.Figure:
    """Grafico comparativo de MAE en CV."""
    modelos = list(cv_data.keys())
    maes = [cv_data[m]["mae_mean"] for m in modelos]
    stds = [cv_data[m]["mae_std"] for m in modelos]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=modelos, y=maes,
        error_y=dict(type="data", array=stds, visible=True),
        marker_color=["#059669", "#10B981", "#34D399", "#A7F3D0"],
        text=[f"{m:.1f}+-{s:.1f}" for m, s in zip(maes, stds)],
        textposition="outside",
    ))
    fig.update_layout(
        title=title, yaxis_title=yaxis_title,
        height=350, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
    )
    return fig
