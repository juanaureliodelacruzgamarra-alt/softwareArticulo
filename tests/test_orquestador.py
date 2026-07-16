"""Tests del orquestador (comparativa 4 modelos ML)."""
from __future__ import annotations

import pytest

from src.pipeline.dataset import construir_dataset
from src.pipeline.orquestador import (
    DatosInsuficientes,
    disponible,
    generar_comparativa,
    limpiar_cache,
)


def test_disponible_siempre_true():
    assert disponible() is True


def test_limpiar_cache_noop():
    limpiar_cache()


def test_generar_comparativa_payload_completo(dataset_split):
    payload = generar_comparativa(dataset_split)

    for clave in (
        "fecha_analisis", "problema", "features_usadas",
        "dataset", "ranking", "diagnostico",
        "forecast_7_dias", "serie_real_ultimos_30",
        "predicciones_test",
    ):
        assert clave in payload

    assert len(payload["ranking"]) == 4
    assert len(payload["forecast_7_dias"]) == 7

    assert payload["diagnostico"]["veredicto"] == "ok"
    assert payload["diagnostico"]["ganador"] == payload["ranking"][0]["nombre"]


def test_forecast_no_negativo(dataset_split):
    payload = generar_comparativa(dataset_split)
    for f in payload["forecast_7_dias"]:
        assert f["kg"] >= 0, "el forecast nunca puede ser negativo"


def test_ranking_ordenado(dataset_split):
    payload = generar_comparativa(dataset_split)
    scores = [r["score_compuesto"] for r in payload["ranking"]]
    assert scores == sorted(scores, reverse=True)
