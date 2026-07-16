"""Tests del apartado de validacion (12 modelos + CV + tests)."""
from __future__ import annotations

import numpy as np

from src.pipeline.validacion import (
    generar_validacion,
    limpiar_cache_validacion,
    walk_forward_cv,
    _agregar_cv,
)
from src.pipeline.modelos import (
    _modelo_lineal, _modelo_random_forest,
    _modelo_gradient_boosting, _modelo_mlp,
)


def test_limpiar_cache_validacion_noop():
    limpiar_cache_validacion()


def test_generar_validacion_payload_completo(dataset_split):
    payload = generar_validacion(dataset_split)

    for clave in (
        "duracion_total_ms", "dataset", "ranking_unificado",
        "ganador", "tests_estadisticos", "cross_validation",
        "residuos_ganador",
    ):
        assert clave in payload

    assert len(payload["ranking_unificado"]) >= 10

    escuelas = {r["escuela"] for r in payload["ranking_unificado"]}
    assert "machine_learning" in escuelas
    assert "estadistica" in escuelas
    assert "hibrido" in escuelas

    for r in payload["ranking_unificado"]:
        assert "metricas_extra" in r
        for k in ("mse_kg2", "smape_pct", "mase", "theil_u"):
            assert k in r["metricas_extra"]

    tests = payload["tests_estadisticos"]
    assert len(tests["serie_original"]) == 2
    assert len(tests["residuos_ganador"]) == 3
    assert 1 <= len(tests["diebold_mariano"]) <= 3

    assert payload["cross_validation"]["n_folds"] >= 2

    res = payload["residuos_ganador"]
    assert isinstance(res["media"], (int, float))
    assert isinstance(res["std"], (int, float))
    assert res["std"] >= 0


def test_generar_validacion_ganador_tiene_atributos(dataset_split):
    payload = generar_validacion(dataset_split)
    g = payload["ganador"]
    for k in ("nombre", "escuela", "familia", "score"):
        assert k in g


def test_walk_forward_cv_produce_folds_ordenados():
    rng = np.random.default_rng(7)
    n_features = 5
    X = rng.normal(0, 1, (60, n_features))
    y = X.sum(axis=1) + rng.normal(0, 0.1, 60)

    factories = [("Ridge", _modelo_lineal)]
    resultados = walk_forward_cv(X, y, factories, n_folds=4, min_train_size=20)

    folds = resultados["Ridge"]
    assert len(folds) >= 3
    for i in range(1, len(folds)):
        assert folds[i]["n_train"] > folds[i - 1]["n_train"]


def test_walk_forward_cv_todos_los_modelos(arrays_sinteticos):
    X_train, y_train, X_test, y_test = arrays_sinteticos
    X = np.vstack([X_train, X_test])
    y = np.concatenate([y_train, y_test])

    factories = [
        ("Regresion Lineal (Ridge)", _modelo_lineal),
        ("Random Forest", _modelo_random_forest),
        ("Gradient Boosting", _modelo_gradient_boosting),
        ("Red Neuronal MLP", _modelo_mlp),
    ]
    resultados = walk_forward_cv(X, y, factories, n_folds=3, min_train_size=15)

    for nombre in [f[0] for f in factories]:
        assert nombre in resultados

    agg = _agregar_cv(resultados)
    for nombre in [f[0] for f in factories]:
        assert nombre in agg
    assert len(agg) >= 1, "al menos un modelo debe completar CV"
