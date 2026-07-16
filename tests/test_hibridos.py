"""Tests de modelos hibridos."""
from __future__ import annotations

import numpy as np

from src.pipeline.hibridos import (
    entrenar_hibridos,
    hibrido_residual,
    hibrido_stacking,
)


def test_entrenar_hibridos_devuelve_dos_modelos(dataset_split):
    split = dataset_split
    resultados = entrenar_hibridos(
        split.y_train, split.y_test, split.X_train, split.X_test,
    )
    assert len(resultados) == 2
    familias = {r.familia for r in resultados}
    assert familias == {"hibrido_residual", "hibrido_stacking"}


def test_hibrido_residual_metricas_validas(dataset_split):
    split = dataset_split
    r = hibrido_residual(
        split.y_train, split.y_test, split.X_train, split.X_test,
    )
    assert r.mae >= 0
    assert r.rmse >= 0
    assert r.entrenamiento_ms > 0
    assert len(r.prediccion_test) == len(split.y_test)
    assert r.familia == "hibrido_residual"


def test_hibrido_stacking_metricas_validas(dataset_split):
    split = dataset_split
    r = hibrido_stacking(
        split.y_train, split.y_test, split.X_train, split.X_test,
    )
    assert r.mae >= 0
    assert r.rmse >= 0
    assert r.entrenamiento_ms > 0
    assert len(r.prediccion_test) == len(split.y_test)
    assert r.familia == "hibrido_stacking"


def test_hibridos_con_arrays_pequenos():
    rng = np.random.default_rng(42)
    n_train, n_test = 30, 10
    X_train = rng.normal(0, 1, (n_train, 11))
    X_test = rng.normal(0, 1, (n_test, 11))
    y_train = 50 + np.arange(n_train, dtype=float) * 0.5 + rng.normal(0, 3, n_train)
    y_test = 50 + np.arange(n_train, n_train + n_test, dtype=float) * 0.5 + rng.normal(0, 3, n_test)

    resultados = entrenar_hibridos(y_train, y_test, X_train, X_test)
    assert len(resultados) == 2
    for r in resultados:
        assert r.mae >= 0
        assert r.entrenamiento_ms > 0
