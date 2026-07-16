"""Definicion, entrenamiento y evaluacion de los 4 modelos comparados.

Los 4 fueron elegidos para cubrir familias distintas del panorama de ML
supervisado tabular — esa diversidad es la que permite que la comparacion
del tesis tenga sentido:

  1. Regresion Lineal       — baseline lineal, sirve para verificar cuanto
                               aporta la no-linealidad.
  2. Random Forest          — ensemble de arboles (bagging), robusto a
                               outliers, no requiere escalamiento.
  3. Gradient Boosting      — ensemble secuencial (boosting), suele ganar en
                               competencias con datasets pequenos.
  4. MLP (Red Neuronal)     — perceptron multicapa; permite ver si una red
                               chica supera a los ensembles clasicos.

Todos usan hiperparametros conservadores: el dataset es pequeño (~30-50
filas), asi que arboles poco profundos y redes pequeñas evitan overfitting.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


def _envolver_log(estimador):
    """Envuelve un estimador con transformacion log1p en el target. Ideal
    cuando kg va de 0 a miles: estabiliza varianza y ayuda a que R² sea
    positivo. La inversion (expm1) es automatica al predecir."""
    return TransformedTargetRegressor(
        regressor=estimador, func=np.log1p, inverse_func=np.expm1,
    )


@dataclass
class ResultadoModelo:
    nombre: str
    familia: str
    hiperparametros: dict
    mae: float           # kg
    rmse: float          # kg
    r2: float            # -inf..1
    mape_pct: float      # %
    entrenamiento_ms: float
    prediccion_test: list[float]   # y_pred en el conjunto de test
    modelo_entrenado: object       # para forecast posterior
    score_compuesto: float = 0.0   # se calcula en el orquestador


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE robusto: ignora dias con y_true muy cerca de cero para no
    inflarlo (domingos con 0 kg producirian division por cero)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 1.0  # >1 kg
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _entrenar_y_evaluar(
    nombre: str,
    familia: str,
    factory: Callable[[], object],
    hiper: dict,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> ResultadoModelo:
    """Ejecuta el ciclo estandar: fit → predict → metricas. Mide wall-clock."""
    modelo = factory()
    t0 = time.perf_counter()
    modelo.fit(X_train, y_train)
    entrenamiento_ms = (time.perf_counter() - t0) * 1000

    y_pred = modelo.predict(X_test)
    # Kg no puede ser negativo; algunos modelos (lineal, MLP) pueden emitirlo
    # cerca de dias con 0. Recortar a 0 para que la comparacion sea justa.
    y_pred = np.clip(y_pred, 0.0, None)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    mape = _mape(y_test, y_pred)

    return ResultadoModelo(
        nombre=nombre, familia=familia, hiperparametros=hiper,
        mae=round(mae, 2), rmse=round(rmse, 2), r2=round(r2, 4),
        mape_pct=round(mape, 2),
        entrenamiento_ms=round(entrenamiento_ms, 2),
        prediccion_test=[round(float(v), 2) for v in y_pred],
        modelo_entrenado=modelo,
    )


# ---------- Factories de modelos ----------
# Cada uno documenta el "por que" de sus hiperparametros.

def _modelo_lineal():
    """Regresion lineal regularizada (Ridge, alpha=1.0).

    RobustScaler (mediana/IQR) para features, inmune a shift de distribucion
    train→test. Sin log1p en el target: con series largas de tendencia alcista,
    la extrapolacion en log-space produce explosion por expm1. Ridge con
    features en escala original es mas estable para este caso."""
    return Pipeline([
        ("scaler", RobustScaler()),
        ("ridge", Ridge(alpha=1.0, random_state=42)),
    ])


def _modelo_random_forest():
    """RF con 200 arboles, profundidad limitada y mas hojas para regularizar
    en dataset chico. random_state para reproducibilidad del tesis."""
    return _envolver_log(RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    ))


def _modelo_gradient_boosting():
    """GBR con learning rate bajo, mas arboles superficiales y subsample para
    reducir varianza — configuracion estandar para tabular chico."""
    return _envolver_log(GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=42,
    ))


def _modelo_mlp():
    """Perceptron multicapa con 2 capas ocultas (16, 8). Red pequeña por el
    tamaño del dataset. RobustScaler (mediana/IQR) para features. Sin log1p
    en target por la misma razon que Ridge: shift de distribucion produce
    extrapolacion en log-space que expm1 explota. L2 (alpha) + early_stopping."""
    return Pipeline([
        ("scaler", RobustScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(16, 8),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.005,
            max_iter=3000,
            early_stopping=True,
            n_iter_no_change=30,
            validation_fraction=0.15,
            random_state=42,
        )),
    ])


def entrenar_todos(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
) -> list[ResultadoModelo]:
    """Entrena y evalua los 4 modelos con las mismas particiones para que la
    comparacion sea justa."""
    especificaciones = [
        (
            "Regresión Lineal (Ridge)", "lineal",
            _modelo_lineal,
            {"metodo": "Ridge", "alpha": 1.0, "scaler": "RobustScaler"},
        ),
        (
            "Random Forest", "ensemble_bagging",
            _modelo_random_forest,
            {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 3,
             "max_features": "sqrt", "target": "log1p"},
        ),
        (
            "Gradient Boosting", "ensemble_boosting",
            _modelo_gradient_boosting,
            {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 3,
             "subsample": 0.8, "target": "log1p"},
        ),
        (
            "Red Neuronal MLP", "red_neuronal",
            _modelo_mlp,
            {"hidden_layers": [16, 8], "activation": "relu", "optimizer": "adam",
             "alpha_L2": 0.01, "early_stopping": True, "scaler": "RobustScaler"},
        ),
    ]
    resultados: list[ResultadoModelo] = []
    for nombre, familia, factory, hiper in especificaciones:
        resultados.append(_entrenar_y_evaluar(
            nombre, familia, factory, hiper,
            X_train, y_train, X_test, y_test,
        ))
    return resultados


def rankear(resultados: list[ResultadoModelo]) -> list[ResultadoModelo]:
    """Asigna `score_compuesto` a cada modelo y devuelve la lista ordenada
    de mejor a peor.

    Formula (mayor es mejor):
      score = 0.4 * R²_norm + 0.35 * (1 - MAE_norm) + 0.25 * (1 - RMSE_norm)

    Donde `*_norm` es la normalizacion min-max dentro del conjunto de 4
    modelos evaluados. R² se recorta a [0, 1] antes de normalizar
    (valores negativos = peor que la media = irrecuperable).
    """
    if not resultados:
        return resultados

    r2s = np.array([max(0.0, r.r2) for r in resultados])
    maes = np.array([r.mae for r in resultados])
    rmses = np.array([r.rmse for r in resultados])

    def _norm_min_max(v: np.ndarray) -> np.ndarray:
        lo, hi = v.min(), v.max()
        if hi - lo < 1e-9:
            return np.zeros_like(v)
        return (v - lo) / (hi - lo)

    r2_norm = _norm_min_max(r2s)
    mae_norm = _norm_min_max(maes)
    rmse_norm = _norm_min_max(rmses)

    for i, r in enumerate(resultados):
        r.score_compuesto = round(float(
            0.40 * r2_norm[i] +
            0.35 * (1.0 - mae_norm[i]) +
            0.25 * (1.0 - rmse_norm[i])
        ), 4)

    return sorted(resultados, key=lambda r: r.score_compuesto, reverse=True)
