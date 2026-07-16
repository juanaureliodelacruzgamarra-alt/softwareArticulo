"""Fixtures compartidos para tests del pipeline."""
from __future__ import annotations

import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ignorar src/pipeline/ en la recoleccion de tests (las funciones que empiezan
# con test_ en pruebas_estadisticas.py no son tests de pytest).
collect_ignore = ["../src"]


@pytest.fixture(scope="session")
def dataset_csv() -> str:
    """Genera un CSV sintetico de 60 dias con tendencia y estacionalidad
    semanal (similar al patron del dataset publico de retail)."""
    rng = np.random.default_rng(42)
    n_dias = 60
    inicio = date.today() - timedelta(days=n_dias - 1)
    fechas = [inicio + timedelta(days=i) for i in range(n_dias)]
    t = np.arange(n_dias)
    tendencia = 100 + 0.5 * t
    estacional = 20 * np.sin(2 * np.pi * t / 7)
    ruido = rng.normal(0, 5, n_dias)
    kg = tendencia + estacional + ruido
    kg = np.maximum(kg, 1.0)

    df = pd.DataFrame({"fecha": [f.isoformat() for f in fechas], "kg": kg})

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    df.to_csv(tmp, index=False)
    tmp.close()
    yield tmp.name
    Path(tmp.name).unlink(missing_ok=True)


@pytest.fixture(scope="session")
def dataset_split(dataset_csv):
    """Construye un DatasetSplit a partir del CSV sintetico."""
    from src.pipeline.dataset import construir_dataset
    return construir_dataset(dataset_csv)


@pytest.fixture()
def series_sinteticas():
    """Series limpias para probar tests estadisticos sin ruido del ORM."""
    rng = np.random.default_rng(42)
    n = 60
    t = np.arange(n)
    tendencia = 100 + 2 * t
    estacional = 30 * np.sin(2 * np.pi * t / 7)
    ruido = rng.normal(0, 10, n)
    y = tendencia + estacional + ruido
    return y, rng


@pytest.fixture()
def arrays_sinteticos():
    """Features y target sinteticos para tests de modelos ML.
    Los targets son siempre positivos para evitar NaN en log1p."""
    rng = np.random.default_rng(42)
    n_train, n_test, n_features = 40, 20, 11
    X_train = rng.normal(0, 1, (n_train, n_features))
    X_test = rng.normal(0, 1, (n_test, n_features))
    y_train = X_train.sum(axis=1) + rng.normal(0, 2, n_train) + 50
    y_test = X_test.sum(axis=1) + rng.normal(0, 2, n_test) + 50
    y_train = np.maximum(y_train, 1.0)
    y_test = np.maximum(y_test, 1.0)
    return X_train, y_train, X_test, y_test
