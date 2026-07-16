"""Construye contexto del dashboard para respuestas personalizadas."""

from __future__ import annotations

from typing import Any


def build_context(comparativa: dict | None, validacion: dict | None) -> str:
    """Construye un bloque de texto con el estado actual del dashboard
    para que las respuestas (FAQ o AI) puedan referenciar datos concretos."""
    if not validacion:
        return ""

    parts = []

    ganador = validacion.get("ganador", {})
    ranking = validacion.get("ranking_unificado", [])
    ds = validacion.get("dataset", {})

    if ganador:
        parts.append(
            f"Modelo ganador: {ganador.get('nombre', '?')} "
            f"(escuela: {ganador.get('escuela', '?')}, "
            f"familia: {ganador.get('familia', '?')}, "
            f"score: {ganador.get('score', '?')})"
        )

    if ranking:
        top = ranking[0]
        parts.append(
            f"Metricas del ganador: MAE={top.get('mae', '?')} kg, "
            f"RMSE={top.get('rmse', '?')} kg, R2={top.get('r2', '?')}, "
            f"MAPE={top.get('mape_pct', '?')}%"
        )

    if ranking and len(ranking) >= 2:
        parts.append(f"Total modelos evaluados: {len(ranking)}")
        parts.append(f"Segundo lugar: {ranking[1].get('nombre', '?')}")

    if ds:
        parts.append(
            f"Dataset: {ds.get('n_total', '?')} dias, "
            f"{ds.get('n_train', '?')} train, {ds.get('n_test', '?')} test. "
            f"Rango: {ds.get('fecha_inicio', '?')} -> {ds.get('fecha_fin', '?')}"
        )

    return "\n".join(parts)
