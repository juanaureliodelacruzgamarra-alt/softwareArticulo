"""Baselines estadisticos y modelos clasicos de series temporales.

Estos modelos NO son de scikit-learn: son enfoques estadisticos historicos
que dan un piso de comparacion contra el cual la tesis debe demostrar que
los modelos ML aportan valor. Los tres pilares:

  1. NAIVE          — "manana igual que hoy". El baseline mas cruel.
  2. SEASONAL NAIVE — "manana igual que hace 7 dias". Aprovecha la
                      estacionalidad semanal del camal.
  3. ARIMA          — Auto-Regresivo Integrado de Medias Moviles (Box-Jenkins).
                      El clasico de los pronosticos economicos.
  4. SARIMA         — ARIMA con componente estacional semanal.
  5. HOLT-WINTERS   — Suavizado exponencial con tendencia + estacionalidad.
  6. PROPHET        — Descomposicion aditiva de Facebook: tendencia + semanal
                      + anual + holidays. Robusto a datos faltantes.
"""
from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Silenciar warnings de statsmodels / prophet — el tesis solo necesita
# resultados finales, no cada iteracion de convergencia.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

log = logging.getLogger(__name__)


@dataclass
class ResultadoBaseline:
    """Espejo de `modelos.ResultadoModelo` pero para baselines estadisticos.
    Se armoniza el shape para que ambos alimenten el mismo ranking."""
    nombre: str
    familia: str
    hiperparametros: dict
    mae: float
    rmse: float
    r2: float
    mape_pct: float
    entrenamiento_ms: float
    prediccion_test: list[float]
    modelo_entrenado: Any = None
    score_compuesto: float = 0.0


def _metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_pred = np.clip(y_pred, 0.0, None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mask = y_true > 1.0
    mape = float(
        np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    ) if mask.any() else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape, "y_pred": y_pred}


# ---------- 1. Naive ----------

def entrenar_naive(y_train: np.ndarray, y_test: np.ndarray) -> ResultadoBaseline:
    """Naive: la prediccion de manana es el ultimo valor observado en train
    (aplicado a cada dia de test). No requiere entrenamiento."""
    t0 = time.perf_counter()
    ultimo = float(y_train[-1])
    y_pred = np.full_like(y_test, ultimo, dtype=float)
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre="Naive (último valor)", familia="baseline_naive",
        hiperparametros={"metodo": "y_{t+1} = y_t"},
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
    )


# ---------- 2. Seasonal Naive (7 dias) ----------

def entrenar_seasonal_naive(
    y_train: np.ndarray, y_test: np.ndarray, periodo: int = 7,
) -> ResultadoBaseline:
    """Seasonal Naive: la prediccion es el valor del mismo dia de la semana
    anterior. Sorprendentemente competitivo cuando hay estacionalidad fuerte."""
    t0 = time.perf_counter()
    y_hist = np.concatenate([y_train, y_test])
    n_train = len(y_train)
    y_pred = np.array([
        y_hist[n_train + i - periodo] if (n_train + i - periodo) >= 0
        else float(np.mean(y_train))
        for i in range(len(y_test))
    ])
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre="Seasonal Naive (7 días)", familia="baseline_estacional",
        hiperparametros={"periodo": periodo, "metodo": "y_{t} = y_{t-7}"},
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
    )


# ---------- 3. ARIMA ----------

def entrenar_arima(
    y_train: np.ndarray, y_test: np.ndarray, order: tuple = (2, 1, 2),
) -> ResultadoBaseline:
    """ARIMA(p,d,q) manual — orden conservador que suele funcionar para
    series con tendencia debil. Para tesis avanzado se puede sustituir por
    auto_arima (pmdarima) pero preferimos determinismo y transparencia."""
    from statsmodels.tsa.arima.model import ARIMA

    t0 = time.perf_counter()
    try:
        modelo = ARIMA(y_train, order=order)
        fit = modelo.fit()
        y_pred = np.asarray(fit.forecast(steps=len(y_test)))
    except Exception as e:
        log.warning("ARIMA fallo, cayendo a media: %s", e)
        y_pred = np.full_like(y_test, float(np.mean(y_train)), dtype=float)
        fit = None
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre=f"ARIMA{order}", familia="estadistico_arima",
        hiperparametros={"order_pdq": list(order), "metodo": "Box-Jenkins"},
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
        modelo_entrenado=fit,
    )


# ---------- 4. SARIMA ----------

def entrenar_sarima(
    y_train: np.ndarray, y_test: np.ndarray,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple = (1, 0, 1, 7),
) -> ResultadoBaseline:
    """SARIMA — ARIMA con componente estacional semanal (s=7). El componente
    (P=1, D=0, Q=1) captura la periodicidad domingos-vs-dias-laborables del
    camal."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    t0 = time.perf_counter()
    try:
        modelo = SARIMAX(
            y_train, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
        )
        fit = modelo.fit(disp=False, maxiter=200)
        y_pred = np.asarray(fit.forecast(steps=len(y_test)))
    except Exception as e:
        log.warning("SARIMA fallo: %s", e)
        y_pred = np.full_like(y_test, float(np.mean(y_train)), dtype=float)
        fit = None
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre=f"SARIMA{order}x{seasonal_order}", familia="estadistico_sarima",
        hiperparametros={
            "order_pdq": list(order),
            "seasonal_PDQs": list(seasonal_order),
            "metodo": "Box-Jenkins estacional",
        },
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
        modelo_entrenado=fit,
    )


# ---------- 5. Holt-Winters (suavizado exponencial triple) ----------

def entrenar_holt_winters(
    y_train: np.ndarray, y_test: np.ndarray, periodo: int = 7,
) -> ResultadoBaseline:
    """Suavizado exponencial de Holt-Winters con estacionalidad aditiva
    semanal. Para series positivas con muchos ceros usa modo aditivo (el
    multiplicativo se rompe con ceros)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    t0 = time.perf_counter()
    try:
        # Necesitamos al menos 2 ciclos completos para Holt-Winters
        # estacional.
        if len(y_train) < 2 * periodo:
            raise ValueError(f"Requiere >= {2*periodo} observaciones")
        modelo = ExponentialSmoothing(
            y_train, trend="add", seasonal="add",
            seasonal_periods=periodo, initialization_method="estimated",
        )
        fit = modelo.fit(optimized=True)
        y_pred = np.asarray(fit.forecast(steps=len(y_test)))
    except Exception as e:
        log.warning("Holt-Winters fallo: %s", e)
        y_pred = np.full_like(y_test, float(np.mean(y_train)), dtype=float)
        fit = None
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre="Holt-Winters (ETS aditivo)", familia="estadistico_ets",
        hiperparametros={"trend": "add", "seasonal": "add", "periodo": periodo},
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
        modelo_entrenado=fit,
    )


# ---------- 6. STL Forecast (descomposicion aditiva - alternativa Prophet-like) ----------

def entrenar_stl_forecast(
    y_train: np.ndarray, y_test: np.ndarray, periodo: int = 7,
) -> ResultadoBaseline:
    """STL Decomposition + Forecast: descompone la serie en tendencia +
    estacionalidad + residuo (via LOESS) y pronostica cada componente por
    separado. Es el enfoque "Prophet-like" clasico de statsmodels — pure
    Python, siempre disponible, muy similar en filosofia a Prophet."""
    from statsmodels.tsa.forecasting.stl import STLForecast
    from statsmodels.tsa.arima.model import ARIMA

    t0 = time.perf_counter()
    try:
        if len(y_train) < 2 * periodo:
            raise ValueError(f"Requiere >= {2*periodo} observaciones")
        modelo = STLForecast(
            y_train, ARIMA, model_kwargs=dict(order=(1, 1, 0), trend="n"),
            period=periodo, robust=True,
        )
        fit = modelo.fit()
        y_pred = np.asarray(fit.forecast(steps=len(y_test)))
    except Exception as e:
        log.warning("STL Forecast fallo: %s", e)
        y_pred = np.full_like(y_test, float(np.mean(y_train)), dtype=float)
        fit = None
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre="STL Forecast (LOESS + ARIMA)",
        familia="estadistico_stl",
        hiperparametros={
            "periodo": periodo, "descomposicion": "STL_LOESS",
            "componente_arima": "(1,1,0)", "robust": True,
        },
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
        modelo_entrenado=fit,
    )


# ---------- 7. Prophet (opcional, requiere cmdstan) ----------

def entrenar_prophet(
    y_train: np.ndarray, y_test: np.ndarray, fechas_train: list, fechas_test: list,
) -> ResultadoBaseline:
    """Prophet de Facebook: descompone la serie en tendencia + estacionalidad
    semanal + anual + festivos. OPCIONAL — requiere backend cmdstan (C++)
    instalado por separado. Si el backend no esta disponible, la funcion
    devuelve None y el orquestador simplemente lo omite del ranking.

    En Windows sin compilador C++, cmdstan no se puede instalar. Como
    alternativa, se ofrece STL Forecast (mismo enfoque de descomposicion)
    que si funciona en pure Python."""
    try:
        from prophet import Prophet
    except ImportError:
        log.warning("Prophet no instalado, saltando")
        return None  # type: ignore[return-value]

    # Prophet imprime a stdout — capturarlo por si acaso
    import io, contextlib
    t0 = time.perf_counter()
    try:
        df_train = pd.DataFrame({
            "ds": pd.to_datetime(fechas_train),
            "y": y_train.astype(float),
        })
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            modelo = Prophet(
                growth="linear",
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=False,
                seasonality_mode="additive",
                interval_width=0.90,
            )
            modelo.fit(df_train)
            future = pd.DataFrame({"ds": pd.to_datetime(fechas_test)})
            forecast = modelo.predict(future)
        y_pred = np.asarray(forecast["yhat"].values)
    except Exception as e:
        # Prophet requiere cmdstan (C++) — en Windows sin compilador es normal
        # que falle. Se omite del ranking.
        log.warning("Prophet no disponible (%s), se omite del ranking", e)
        return None  # type: ignore[return-value]
    ms = (time.perf_counter() - t0) * 1000
    m = _metricas(y_test, y_pred)
    return ResultadoBaseline(
        nombre="Prophet (Facebook)", familia="estadistico_prophet",
        hiperparametros={
            "growth": "linear",
            "weekly_seasonality": True,
            "yearly_seasonality": False,
            "seasonality_mode": "additive",
        },
        mae=round(m["mae"], 2), rmse=round(m["rmse"], 2),
        r2=round(m["r2"], 4), mape_pct=round(m["mape"], 2),
        entrenamiento_ms=round(ms, 2),
        prediccion_test=[round(float(v), 2) for v in m["y_pred"]],
        modelo_entrenado=modelo,
    )


def entrenar_todos_baselines(
    y_train: np.ndarray, y_test: np.ndarray,
    fechas_train: list, fechas_test: list,
) -> list[ResultadoBaseline]:
    """Entrena los 6 baselines/modelos estadisticos. Ninguno usa las features
    tabulares — solo la serie temporal — para poder compararse "de igual a
    igual" con los ML pero desde otra escuela."""
    resultados: list[ResultadoBaseline] = [
        entrenar_naive(y_train, y_test),
        entrenar_seasonal_naive(y_train, y_test),
        entrenar_arima(y_train, y_test),
        entrenar_sarima(y_train, y_test),
        entrenar_holt_winters(y_train, y_test),
        entrenar_stl_forecast(y_train, y_test),
    ]
    # Prophet es opcional — se agrega solo si el backend cmdstan esta
    # instalado (en Windows sin compilador C++ generalmente NO lo esta).
    prophet_r = entrenar_prophet(y_train, y_test, fechas_train, fechas_test)
    if prophet_r is not None:
        resultados.append(prophet_r)
    return resultados
