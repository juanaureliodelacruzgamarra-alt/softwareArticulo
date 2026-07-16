"""Tests de los 4 modelos ML."""
from __future__ import annotations

from src.pipeline.modelos import entrenar_todos, rankear


def test_entrenar_todos_devuelve_cuatro_modelos(arrays_sinteticos):
    X_train, y_train, X_test, y_test = arrays_sinteticos
    resultados = entrenar_todos(X_train, y_train, X_test, y_test)
    assert len(resultados) == 4
    familias = {r.familia for r in resultados}
    assert familias == {"lineal", "ensemble_bagging", "ensemble_boosting", "red_neuronal"}


def test_metricas_son_numericas_y_coherentes(arrays_sinteticos):
    X_train, y_train, X_test, y_test = arrays_sinteticos
    resultados = entrenar_todos(X_train, y_train, X_test, y_test)
    for r in resultados:
        assert r.mae >= 0
        assert r.rmse >= 0
        assert r.rmse >= r.mae - 1e-6, "RMSE >= MAE"
        assert r.mape_pct >= 0
        assert r.entrenamiento_ms > 0
        assert len(r.prediccion_test) == len(y_test)
        assert all(p >= 0 for p in r.prediccion_test)


def test_rankear_ordena_descendente_y_asigna_scores(arrays_sinteticos):
    X_train, y_train, X_test, y_test = arrays_sinteticos
    resultados = entrenar_todos(X_train, y_train, X_test, y_test)
    ranking = rankear(resultados)
    scores = [r.score_compuesto for r in ranking]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_rankear_vacio():
    assert rankear([]) == []
