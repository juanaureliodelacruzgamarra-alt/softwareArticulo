"""Tests de las pruebas estadisticas."""
from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.pruebas_estadisticas import (
    metricas_adicionales,
    test_adf as prueba_adf,
    test_diebold_mariano as prueba_dm,
    test_durbin_watson as prueba_dw,
    test_kpss as prueba_kpss,
    test_ljung_box as prueba_ljung_box,
    test_shapiro_wilk as prueba_shapiro,
)


def test_adf_detecta_serie_estacionaria():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 100)
    r = prueba_adf(y)
    assert r.conclusion == "rechaza"
    assert r.p_valor < 0.05


def test_adf_detecta_serie_con_tendencia_no_estacionaria():
    y = np.arange(100).astype(float)
    r = prueba_adf(y)
    assert r.conclusion == "no_rechaza"


def test_kpss_complementario():
    y = np.arange(100).astype(float)
    r = prueba_kpss(y)
    assert r.conclusion == "rechaza"


def test_ljung_box_sobre_ruido_blanco_no_rechaza():
    rng = np.random.default_rng(1)
    residuos = rng.normal(0, 1, 60)
    r = prueba_ljung_box(residuos, lags=10)
    assert r.conclusion in ("no_rechaza", "no_aplicable")


def test_ljung_box_sobre_serie_autocorrelacionada_rechaza():
    rng = np.random.default_rng(2)
    n = 100
    y = np.zeros(n)
    y[0] = 1.0
    for i in range(1, n):
        y[i] = 0.9 * y[i - 1] + rng.normal()
    r = prueba_ljung_box(y, lags=10)
    assert r.conclusion == "rechaza"


def test_shapiro_wilk_sobre_normal_no_rechaza():
    rng = np.random.default_rng(3)
    residuos = rng.normal(0, 1, 50)
    r = prueba_shapiro(residuos)
    assert r.conclusion == "no_rechaza"


def test_shapiro_wilk_sobre_uniforme_rechaza():
    rng = np.random.default_rng(4)
    residuos = rng.uniform(-5, 5, 60)
    r = prueba_shapiro(residuos)
    assert r.conclusion == "rechaza"


def test_durbin_watson_alrededor_de_2_no_rechaza():
    rng = np.random.default_rng(5)
    residuos = rng.normal(0, 1, 100)
    r = prueba_dw(residuos)
    assert 1.5 <= r.estadistico <= 2.5
    assert r.conclusion == "no_rechaza"


def test_diebold_mariano_con_modelo_claramente_mejor():
    rng = np.random.default_rng(10)
    n = 40
    y_true = np.arange(n, dtype=float)
    y_pred_bueno = y_true + rng.normal(0, 0.5, n)
    y_pred_malo = y_true + rng.normal(20, 3, n)
    r = prueba_dm(y_true, y_pred_bueno, y_pred_malo, "bueno", "malo")
    assert r.conclusion == "rechaza"


def test_diebold_mariano_con_dos_modelos_iguales_no_rechaza():
    rng = np.random.default_rng(6)
    y_true = rng.normal(0, 1, 30)
    y_pred = y_true + rng.normal(0, 0.5, 30)
    r = prueba_dm(y_true, y_pred, y_pred, "A", "B")
    assert r.conclusion in ("no_rechaza", "no_aplicable")


def test_metricas_adicionales_valores_razonables():
    y_train = np.arange(30, dtype=float)
    y_true = np.array([30, 31, 32, 33, 34.0])
    y_pred = np.array([30, 31, 32, 33, 34.0])
    m = metricas_adicionales(y_train, y_true, y_pred)
    assert m["mse_kg2"] == pytest.approx(0.0, abs=0.01)
    assert m["smape_pct"] == pytest.approx(0.0, abs=0.01)
    assert m["mase"] == 0.0
    assert m["theil_u"] == 0.0
