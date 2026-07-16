"""Tests de los 6-7 baselines estadisticos."""
from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.baselines import (
    entrenar_arima,
    entrenar_holt_winters,
    entrenar_naive,
    entrenar_sarima,
    entrenar_seasonal_naive,
    entrenar_stl_forecast,
    entrenar_todos_baselines,
)


def test_naive_prediccion_es_ultimo_valor():
    y_train = np.array([1, 2, 3, 4, 5.0])
    y_test = np.array([0, 0, 0.0])
    r = entrenar_naive(y_train, y_test)
    assert all(p == 5.0 for p in r.prediccion_test)
    assert r.familia == "baseline_naive"


def test_seasonal_naive_toma_valor_de_hace_7_dias():
    y_train = np.arange(20).astype(float)
    y_test = np.array([100.0, 200.0, 300.0])
    r = entrenar_seasonal_naive(y_train, y_test, periodo=7)
    assert r.prediccion_test[0] == 13.0


def test_arima_entrena_y_devuelve_estructura_valida(series_sinteticas):
    y, _ = series_sinteticas
    r = entrenar_arima(y[:50], y[50:])
    assert r.familia == "estadistico_arima"
    assert r.mae >= 0 and r.rmse >= 0
    assert len(r.prediccion_test) == 10


def test_sarima_captura_semanalidad(series_sinteticas):
    y, _ = series_sinteticas
    r = entrenar_sarima(y[:50], y[50:])
    assert r.familia == "estadistico_sarima"
    assert r.entrenamiento_ms > 0


def test_holt_winters_falla_gracefully_con_pocos_datos():
    y_train = np.array([1, 2, 3, 4.0])
    y_test = np.array([5.0, 6, 7])
    r = entrenar_holt_winters(y_train, y_test, periodo=7)
    assert all(p == pytest.approx(2.5, abs=0.5) for p in r.prediccion_test)


def test_stl_forecast_entrena_con_serie_suficiente(series_sinteticas):
    y, _ = series_sinteticas
    r = entrenar_stl_forecast(y[:50], y[50:])
    assert r.familia == "estadistico_stl"
    assert len(r.prediccion_test) == 10


def test_entrenar_todos_baselines_al_menos_seis_modelos(dataset_split):
    split = dataset_split
    fechas_train = [
        f.isoformat() for f in split.df_full["fecha"].iloc[:split.n_train]
    ]
    fechas_test = [f.isoformat() for f in split.fechas_test]
    baselines = entrenar_todos_baselines(
        split.y_train, split.y_test, fechas_train, fechas_test,
    )
    assert len(baselines) >= 6
    familias = {b.familia for b in baselines}
    for f in (
        "baseline_naive", "baseline_estacional", "estadistico_arima",
        "estadistico_sarima", "estadistico_ets", "estadistico_stl",
    ):
        assert f in familias
