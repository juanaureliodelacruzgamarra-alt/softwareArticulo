"""Construccion del dataset de series temporales para pronostico de kg diarios.

Lee un CSV con columnas [fecha, kg], rellena dias faltantes con cero y genera
features de calendario y lags/rolling — lo que necesita cualquier modelo tabular
para series temporales.

Convencion: la fecha objetivo del pronostico se llama `target` y los
predictores son columnas laterales. Todos los kg estan en kg.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


# --- Parametros del feature engineering ---
# Se mantienen aqui como constantes para que el tesis pueda documentar la
# eleccion en la seccion "diseño del experimento".
LAG_1 = 1
LAG_7 = 7
LAG_14 = 14
ROLLING_WINDOW_7 = 7
ROLLING_WINDOW_14 = 14

# Minimo de dias con datos para que el entrenamiento tenga sentido.
# Con 21 dias hay unas 7-10 filas usables tras aplicar lag_14 → suficiente
# para validacion cruzada temporal en escala de camal municipal.
MIN_DIAS_HISTORICOS = 21

FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "activity_ratio_14",  # fraccion de dias activos (kg>0) en la ultima quincena
]

TARGET = "kg"


@dataclass
class DatasetSplit:
    """Contiene los splits temporales listos para sklearn."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    fechas_test: list[date]
    df_full: pd.DataFrame  # dataset completo con features para forecast
    n_dias_totales: int
    n_train: int
    n_test: int


def _leer_csv(csv_path: str) -> pd.DataFrame:
    """Lee el dataset desde un archivo CSV con columnas [fecha, kg].
    El CSV debe estar ordenado cronologicamente y sin huecos (dias consecutivos).
    Si hay huecos, _rellenar_dias los cubrira con 0."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset no encontrado: {csv_path}")
    df = pd.read_csv(csv_path, parse_dates=["fecha"])
    df["fecha"] = df["fecha"].dt.date
    df["kg"] = df["kg"].astype(float)
    return df[["fecha", "kg"]]


def _rellenar_dias(df: pd.DataFrame) -> pd.DataFrame:
    """Rellena dias faltantes con 0 kg. Si el CSV ya es continuo (sin huecos),
    esta funcion no modifica nada — se mantiene por robustez."""
    if df.empty:
        return df
    idx = pd.date_range(df["fecha"].min(), df["fecha"].max(), freq="D")
    df = df.set_index("fecha").reindex(idx.date, fill_value=0.0).rename_axis("fecha").reset_index()
    df["kg"] = df["kg"].astype(float)
    return df


def _agregar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Anexa features de calendario + lags + rolling stats.

    Notas:
      - `dropna()` al final elimina las primeras `max(lag, window)` filas que
        no tienen historia suficiente para calcular las features (lag_7).
      - Es fundamental que el rolling_mean/std excluyan la fila actual
        (`shift(1)`), si no habria data leakage (usar hoy para predecir hoy).
    """
    df = df.copy()
    df["fecha_dt"] = pd.to_datetime(df["fecha"])
    df["day_of_week"] = df["fecha_dt"].dt.dayofweek
    df["day_of_month"] = df["fecha_dt"].dt.day
    df["month"] = df["fecha_dt"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    df["lag_1"] = df["kg"].shift(LAG_1)
    df["lag_7"] = df["kg"].shift(LAG_7)
    df["lag_14"] = df["kg"].shift(LAG_14)
    # rolling con shift(1): la media/std usa los N dias PREVIOS, no el actual.
    df["rolling_mean_7"] = df["kg"].shift(1).rolling(ROLLING_WINDOW_7).mean()
    df["rolling_std_7"] = df["kg"].shift(1).rolling(ROLLING_WINDOW_7).std().fillna(0.0)
    df["rolling_mean_14"] = df["kg"].shift(1).rolling(ROLLING_WINDOW_14).mean()
    # Ratio de dias activos en la ultima quincena: da al modelo la señal de
    # "esta el camal en operacion regular o en pausa temporal".
    df["activity_ratio_14"] = (
        (df["kg"] > 0).shift(1).rolling(ROLLING_WINDOW_14).mean().fillna(0.5)
    )

    df = df.dropna(subset=["lag_14", "rolling_mean_14"]).reset_index(drop=True)
    return df


def construir_dataset(
    csv_path: str,
    test_ratio: float = 0.15,
    test_dias_max: int = 21,
) -> DatasetSplit:
    """Lee la serie desde CSV, engendra features, hace split temporal.

    El split es cronologico. Para evitar distribucion de train vs test
    radicalmente distinta cuando hay muchos dias de historia, se usa un tope
    maximo de test_dias_max (default 21).
    Con menos del doble de ese tope, se usa test_ratio proporcional.

    IMPORTANTE: no se hace K-fold aleatorio — al ser serie temporal, mezclar
    dias violaria la causalidad. El split es cronologico.
    """
    df_raw = _leer_csv(csv_path)
    if df_raw.empty:
        raise ValueError("Dataset vacio — verificar el archivo CSV.")

    df_full_serie = _rellenar_dias(df_raw)
    n_dias = len(df_full_serie)
    if n_dias < MIN_DIAS_HISTORICOS:
        raise ValueError(
            f"Se requieren al menos {MIN_DIAS_HISTORICOS} dias de datos historicos "
            f"para entrenar modelos utiles. Actualmente hay {n_dias}."
        )

    df = _agregar_features(df_full_serie)
    if len(df) < 6:
        raise ValueError(
            f"Tras aplicar lags/rolling quedan solo {len(df)} filas — insuficiente."
        )

    X = df[FEATURES].to_numpy(dtype=np.float64)
    y = df[TARGET].to_numpy(dtype=np.float64)
    fechas = df["fecha"].tolist()

    n_total = len(df)
    n_test = max(3, min(
        int(round(n_total * test_ratio)),
        test_dias_max,
        n_total - 3,
    ))
    n_train = n_total - n_test

    return DatasetSplit(
        X_train=X[:n_train],
        y_train=y[:n_train],
        X_test=X[n_train:],
        y_test=y[n_train:],
        fechas_test=fechas[n_train:],
        df_full=df,
        n_dias_totales=n_dias,
        n_train=n_train,
        n_test=n_test,
    )


def construir_fila_forecast(historia: pd.DataFrame, target_date: date) -> np.ndarray:
    """Dada la historia (dataframe con kg hasta el dia anterior a target_date),
    construye el vector de features para predecir target_date.

    Se usa iterativamente en el forecast multi-step: cada dia predicho se
    anexa a la historia para calcular las features del siguiente.
    """
    fecha_dt = pd.Timestamp(target_date)
    kg_series = historia.set_index("fecha")["kg"].astype(float)

    def _get_lag(days_ago: int) -> float:
        fecha_lag = target_date - timedelta(days=days_ago)
        return float(kg_series.get(fecha_lag, 0.0))

    ultimos_7 = kg_series.tail(ROLLING_WINDOW_7).astype(float)
    rolling_mean_7 = float(ultimos_7.mean()) if len(ultimos_7) > 0 else 0.0
    rolling_std_7 = float(ultimos_7.std()) if len(ultimos_7) > 1 else 0.0
    ultimos_14 = kg_series.tail(ROLLING_WINDOW_14).astype(float)
    rolling_mean_14 = float(ultimos_14.mean()) if len(ultimos_14) > 0 else 0.0
    activity_ratio = float((ultimos_14 > 0).mean()) if len(ultimos_14) > 0 else 0.5

    return np.array([[
        fecha_dt.dayofweek,
        fecha_dt.day,
        fecha_dt.month,
        1 if fecha_dt.dayofweek >= 5 else 0,
        _get_lag(1),
        _get_lag(7),
        _get_lag(14),
        rolling_mean_7,
        rolling_std_7,
        rolling_mean_14,
        activity_ratio,
    ]], dtype=np.float64)
