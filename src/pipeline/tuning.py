"""Tuning de hiperparametros via RandomizedSearchCV con validacion walk-forward.

Aplica busqueda aleatoria (mas eficiente que GridSearch para espacios grandes)
a los 4 modelos ML. La validacion interna respeta la temporalidad usando
TimeSeriesSplit de scikit-learn (equivalente a walk-forward interno).

Genera `mejores_hiperparametros.json` en reports/ con los resultados.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

log = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "reports"


@dataclass
class ResultadoTuning:
    nombre: str
    familia: str
    mejores_hiperparametros: dict
    best_score: float
    tuning_time_ms: float
    n_combinaciones_probadas: int
    param_grid: dict


def _envolver_log(estimador):
    return TransformedTargetRegressor(
        regressor=estimador, func=np.log1p, inverse_func=np.expm1,
    )


def _tunear(
    nombre: str, familia: str, pipeline, param_distributions: dict,
    X: np.ndarray, y: np.ndarray, n_iter: int = 30, cv_splits: int = 3,
) -> ResultadoTuning:
    """Ejecuta RandomizedSearchCV con TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(
        pipeline, param_distributions,
        n_iter=n_iter, cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=42, n_jobs=1,
        error_score="raise",
    )
    t0 = time.perf_counter()
    search.fit(X, y)
    ms = (time.perf_counter() - t0) * 1000

    result = ResultadoTuning(
        nombre=nombre, familia=familia,
        mejores_hiperparametros=_flatten_params(search.best_params_),
        best_score=round(float(-search.best_score_), 4),
        tuning_time_ms=round(ms, 2),
        n_combinaciones_probadas=n_iter,
        param_grid={k: str(v) if not isinstance(v, list) else [str(x) for x in v]
                    for k, v in param_distributions.items()},
    )
    log.info("tuning %s: best_params=%s score=%.4f (%d iter, %.0f ms)",
             nombre, result.mejores_hiperparametros,
             result.best_score, n_iter, ms)
    return result


def _flatten_params(params: dict) -> dict:
    """Aplana nombres tipo pipeline__ridge__alpha → alpha."""
    flat = {}
    for k, v in params.items():
        parts = k.split("__")
        key = parts[-1] if len(parts) > 1 else k
        flat[key] = v if isinstance(v, (int, float, str, bool)) else str(v)
    return flat


def tunear_ridge(X: np.ndarray, y: np.ndarray) -> ResultadoTuning:
    pipeline = Pipeline([
        ("scaler", RobustScaler()),
        ("ridge", Ridge(random_state=42)),
    ])
    return _tunear(
        "Regresión Lineal (Ridge)", "lineal", pipeline,
        {
            "ridge__alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
        },
        X, y,
    )


def tunear_random_forest(X: np.ndarray, y: np.ndarray) -> ResultadoTuning:
    pipeline = _envolver_log(RandomForestRegressor(random_state=42, n_jobs=1))
    return _tunear(
        "Random Forest", "ensemble_bagging", pipeline,
        {
            "regressor__n_estimators": [50, 100, 200, 300, 500],
            "regressor__max_depth": [3, 5, 7, 10, None],
            "regressor__min_samples_leaf": [1, 2, 3, 5, 8],
            "regressor__max_features": ["sqrt", "log2", None],
        },
        X, y,
    )


def tunear_gradient_boosting(X: np.ndarray, y: np.ndarray) -> ResultadoTuning:
    pipeline = _envolver_log(GradientBoostingRegressor(random_state=42))
    return _tunear(
        "Gradient Boosting", "ensemble_boosting", pipeline,
        {
            "regressor__n_estimators": [50, 100, 200, 300, 500],
            "regressor__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
            "regressor__max_depth": [2, 3, 4, 5],
            "regressor__subsample": [0.6, 0.8, 1.0],
            "regressor__min_samples_leaf": [1, 3, 5],
        },
        X, y,
    )


def tunear_mlp(X: np.ndarray, y: np.ndarray) -> ResultadoTuning:
    pipeline = Pipeline([
        ("scaler", RobustScaler()),
        ("mlp", MLPRegressor(
            early_stopping=True, n_iter_no_change=20,
            validation_fraction=0.15, random_state=42,
        )),
    ])
    return _tunear(
        "Red Neuronal MLP", "red_neuronal", pipeline,
        {
            "mlp__hidden_layer_sizes": [
                (8,), (16,), (16, 8), (32, 16), (8, 4),
            ],
            "mlp__alpha": [0.0001, 0.001, 0.01, 0.1],
            "mlp__learning_rate_init": [0.001, 0.005, 0.01],
            "mlp__max_iter": [1000, 2000, 3000],
        },
        X, y, n_iter=20,
    )


def tunear_todos(X: np.ndarray, y: np.ndarray) -> list[ResultadoTuning]:
    return [
        tunear_ridge(X, y),
        tunear_random_forest(X, y),
        tunear_gradient_boosting(X, y),
        tunear_mlp(X, y),
    ]


def guardar_resultados_tuning(
    resultados: list[ResultadoTuning],
    output_path: str | None = None,
) -> Path:
    if output_path is None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(REPORTS_DIR / "mejores_hiperparametros.json")

    data = []
    for r in resultados:
        data.append({
            "modelo": r.nombre,
            "familia": r.familia,
            "mejores_hiperparametros": r.mejores_hiperparametros,
            "best_score_neg_mae": r.best_score,
            "tuning_time_ms": r.tuning_time_ms,
            "n_combinaciones_probadas": r.n_combinaciones_probadas,
            "param_grid": r.param_grid,
        })

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    log.info("Resultados de tuning guardados en %s", path)
    return path
