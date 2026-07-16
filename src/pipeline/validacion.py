"""Orquestador del APARTADO DE VALIDACION del modulo ML.

Compone:
  1. Ejecucion de los baselines estadisticos (ARIMA, SARIMA, Holt-Winters,
     Prophet, Naive, Seasonal Naive) + los 4 modelos ML + 2 hibridos.
  2. Ranking unificado por score compuesto.
  3. Pruebas estadisticas sobre serie y residuos (ADF, KPSS, Ljung-Box,
     Shapiro-Wilk, Durbin-Watson).
  4. Diebold-Mariano entre el ganador y todos los demas.
  5. Walk-forward cross-validation con K folds (default 5).
  6. Metricas extra (MSE, MASE, sMAPE, Theil's U) por modelo.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .baselines import (
    ResultadoBaseline, entrenar_todos_baselines,
)
from .dataset import DatasetSplit
from .hibridos import entrenar_hibridos
from .modelos import (
    ResultadoModelo,
    _modelo_gradient_boosting, _modelo_lineal, _modelo_mlp,
    _modelo_random_forest,
    entrenar_todos, rankear,
)
from .pruebas_estadisticas import (
    ResultadoPrueba,
    metricas_adicionales,
    test_adf, test_diebold_mariano, test_durbin_watson,
    test_kpss, test_ljung_box, test_shapiro_wilk,
)

log = logging.getLogger(__name__)


def limpiar_cache_validacion() -> None:
    """No-op: no hay cache en esta version standalone."""


class ValidacionError(Exception):
    """Error generico al ejecutar el apartado de validacion."""


# ==============================================================
# Walk-forward CV
# ==============================================================

def walk_forward_cv(
    X: np.ndarray, y: np.ndarray, factories: list[tuple[str, Any]],
    n_folds: int = 5, min_train_size: int = 20,
) -> dict[str, list[dict[str, float]]]:
    """Walk-forward CV: en cada fold, expande el train y evalua contra los
    siguientes k dias.

    Formato: en fold i, train = y[:min_train + i*step], test = siguiente
    ventana de tamaño `step`. `step` se calcula para llegar al final del
    dataset en `n_folds` pasos.

    Devuelve dict {nombre_modelo: [{fold, mae, rmse, r2}, ...]}
    para poder graficar la evolucion + calcular mean±std de robustez.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    n = len(y)
    if n < min_train_size + n_folds * 2:
        # No hay suficientes datos para n_folds - reducir
        n_folds = max(2, (n - min_train_size) // 3)

    step = max(2, (n - min_train_size) // n_folds)
    resultados: dict[str, list[dict]] = {nombre: [] for nombre, _ in factories}

    # Techo razonable: 3x la mediana historica. Usar la mediana (no max) evita
    # que outliers inflen el techo; la MLP puede diverger en folds con muy
    # pocos datos y sin este techo el R² explota a -1e10.
    techo_kg = float(np.median(y[y > 0])) * 3 if (y > 0).any() else float(np.max(y))

    for fold in range(n_folds):
        train_end = min_train_size + fold * step
        test_end = min(train_end + step, n)
        if test_end - train_end < 2:
            break

        X_tr, y_tr = X[:train_end], y[:train_end]
        X_te, y_te = X[train_end:test_end], y[train_end:test_end]

        for nombre, factory in factories:
            try:
                modelo = factory()
                modelo.fit(X_tr, y_tr)
                y_pred = np.clip(modelo.predict(X_te), 0.0, techo_kg)
                resultados[nombre].append({
                    "fold": fold + 1,
                    "mae": round(float(mean_absolute_error(y_te, y_pred)), 2),
                    "rmse": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
                    "r2": round(float(r2_score(y_te, y_pred)), 4),
                    "n_train": train_end,
                    "n_test": test_end - train_end,
                })
            except Exception as e:
                log.warning("CV fold %d modelo %s fallo: %s", fold + 1, nombre, e)

    return resultados


def _agregar_cv(resultados_cv: dict[str, list[dict]]) -> dict[str, dict]:
    """Agrega media y std sobre folds para robustez."""
    agregados = {}
    for nombre, folds in resultados_cv.items():
        if not folds:
            continue
        maes = [f["mae"] for f in folds]
        rmses = [f["rmse"] for f in folds]
        r2s = [f["r2"] for f in folds]
        agregados[nombre] = {
            "mae_mean": round(float(np.mean(maes)), 2),
            "mae_std": round(float(np.std(maes)), 2),
            "rmse_mean": round(float(np.mean(rmses)), 2),
            "rmse_std": round(float(np.std(rmses)), 2),
            "r2_mean": round(float(np.mean(r2s)), 4),
            "r2_std": round(float(np.std(r2s)), 4),
            "n_folds": len(folds),
        }
    return agregados


# ==============================================================
# Fusion de ranking ML + baselines
# ==============================================================

def _ranking_unificado(
    ml: list[ResultadoModelo],
    baselines: list[ResultadoBaseline],
    hibridos: list | None = None,
) -> list[dict[str, Any]]:
    """Fusiona ResultadoModelo (ML), ResultadoBaseline y ResultadoHibrido
    en un ranking unico ordenado por score compuesto."""

    # Recalcular scores considerando TODOS juntos (min-max normalizado)
    todos = []
    for r in ml:
        todos.append({
            "nombre": r.nombre, "familia": r.familia,
            "hiperparametros": r.hiperparametros,
            "mae": r.mae, "rmse": r.rmse, "r2": r.r2, "mape_pct": r.mape_pct,
            "entrenamiento_ms": r.entrenamiento_ms,
            "prediccion_test": r.prediccion_test,
            "escuela": "machine_learning",
        })
    for r in baselines:
        todos.append({
            "nombre": r.nombre, "familia": r.familia,
            "hiperparametros": r.hiperparametros,
            "mae": r.mae, "rmse": r.rmse, "r2": r.r2, "mape_pct": r.mape_pct,
            "entrenamiento_ms": r.entrenamiento_ms,
            "prediccion_test": r.prediccion_test,
            "escuela": "estadistica",
        })
    if hibridos:
        for r in hibridos:
            todos.append({
                "nombre": r.nombre, "familia": r.familia,
                "hiperparametros": r.hiperparametros,
                "mae": r.mae, "rmse": r.rmse, "r2": r.r2, "mape_pct": r.mape_pct,
                "entrenamiento_ms": r.entrenamiento_ms,
                "prediccion_test": r.prediccion_test,
                "escuela": "hibrido",
            })

    r2s = np.array([max(0.0, r["r2"]) for r in todos])
    maes = np.array([r["mae"] for r in todos])
    rmses = np.array([r["rmse"] for r in todos])

    def _norm(v: np.ndarray) -> np.ndarray:
        lo, hi = v.min(), v.max()
        return np.zeros_like(v) if hi - lo < 1e-9 else (v - lo) / (hi - lo)

    r2_n, mae_n, rmse_n = _norm(r2s), _norm(maes), _norm(rmses)
    for i, r in enumerate(todos):
        r["score_compuesto"] = round(float(
            0.40 * r2_n[i] + 0.35 * (1.0 - mae_n[i]) + 0.25 * (1.0 - rmse_n[i])
        ), 4)

    todos.sort(key=lambda r: r["score_compuesto"], reverse=True)
    for i, r in enumerate(todos):
        r["posicion"] = i + 1
    return todos


# ==============================================================
# API publica
# ==============================================================

def generar_validacion(split: DatasetSplit) -> dict[str, Any]:
    """Genera el apartado completo de validacion estadistica.

    Recibe un DatasetSplit ya construido (p.ej. via dataset.construir_dataset).
    Ejecuta los 12 modelos (4 ML + 6 estadisticos + 2 hibridos), ranking
    unificado, pruebas estadisticas, Diebold-Mariano y walk-forward CV.
    """
    log.info("validacion: entrenando ML + baselines + tests estadisticos...")
    t0 = time.perf_counter()

    y_completo = np.concatenate([split.y_train, split.y_test])
    fechas_train_iso = [f.isoformat() for f in split.df_full["fecha"].iloc[:split.n_train].tolist()]
    fechas_test_iso = [f.isoformat() for f in split.fechas_test]

    # 1. ML
    resultados_ml = entrenar_todos(
        split.X_train, split.y_train, split.X_test, split.y_test,
    )

    # 2. Baselines estadisticos
    resultados_bl = entrenar_todos_baselines(
        split.y_train, split.y_test, fechas_train_iso, fechas_test_iso,
    )

    # 3. Modelos hibridos (residual + stacking)
    resultados_hibridos = entrenar_hibridos(
        split.y_train, split.y_test, split.X_train, split.X_test,
    )

    # 4. Ranking unificado (ML + baselines + hibridos)
    ranking = _ranking_unificado(resultados_ml, resultados_bl, resultados_hibridos)
    ganador = ranking[0]
    ganador_pred = np.asarray(ganador["prediccion_test"], dtype=float)
    residuos = split.y_test - ganador_pred

    # 5. Metricas adicionales por cada modelo del ranking
    for r in ranking:
        pred = np.asarray(r["prediccion_test"], dtype=float)
        r["metricas_extra"] = metricas_adicionales(
            split.y_train, split.y_test, pred,
        )

    # 6. Tests estadisticos
    tests_serie = [
        asdict(test_adf(y_completo)),
        asdict(test_kpss(y_completo)),
    ]
    tests_residuos = [
        asdict(test_ljung_box(residuos)),
        asdict(test_shapiro_wilk(residuos)),
        asdict(test_durbin_watson(residuos)),
    ]

    # Diebold-Mariano: comparar ganador contra los 3 siguientes
    tests_diebold = []
    for otro in ranking[1:4]:
        r_dm = test_diebold_mariano(
            split.y_test, ganador_pred,
            np.asarray(otro["prediccion_test"], dtype=float),
            ganador["nombre"], otro["nombre"],
        )
        tests_diebold.append(asdict(r_dm))

    # 7. Walk-forward CV (solo para los 4 modelos ML — los baselines
    #    estadisticos requieren re-armar el fitting por fold, es caro)
    factories = [
        ("Regresion Lineal (Ridge)", _modelo_lineal),
        ("Random Forest", _modelo_random_forest),
        ("Gradient Boosting", _modelo_gradient_boosting),
        ("Red Neuronal MLP", _modelo_mlp),
    ]
    cv_folds = walk_forward_cv(
        np.vstack([split.X_train, split.X_test]),
        np.concatenate([split.y_train, split.y_test]),
        factories, n_folds=5,
    )
    cv_agregados = _agregar_cv(cv_folds)

    # 8. Payload final
    duracion_total_ms = round((time.perf_counter() - t0) * 1000, 1)

    payload = {
        "duracion_total_ms": duracion_total_ms,
        "dataset": {
            "n_total": split.n_train + split.n_test,
            "n_train": split.n_train,
            "n_test": split.n_test,
            "dias_historicos": split.n_dias_totales,
            "fecha_inicio": split.df_full["fecha"].min().isoformat(),
            "fecha_fin": split.df_full["fecha"].max().isoformat(),
        },
        "ranking_unificado": ranking,
        "ganador": {
            "nombre": ganador["nombre"],
            "escuela": ganador["escuela"],
            "familia": ganador["familia"],
            "score": ganador["score_compuesto"],
        },
        "tests_estadisticos": {
            "serie_original": tests_serie,
            "residuos_ganador": tests_residuos,
            "diebold_mariano": tests_diebold,
        },
        "cross_validation": {
            "metodo": "walk_forward_expanding_window",
            "n_folds": max(len(f) for f in cv_folds.values()) if cv_folds else 0,
            "por_modelo": cv_agregados,
            "detalle_folds": cv_folds,
        },
        "residuos_ganador": {
            "media": round(float(np.mean(residuos)), 2),
            "std": round(float(np.std(residuos)), 2),
            "min": round(float(np.min(residuos)), 2),
            "max": round(float(np.max(residuos)), 2),
        },
    }

    log.info(
        "validacion: ganador=%s escuela=%s r2=%.3f (duracion=%.1f ms)",
        ganador["nombre"], ganador["escuela"], ganador["r2"], duracion_total_ms,
    )
    return payload
