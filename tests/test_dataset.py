"""Tests del dataset adaptado (CSV reader)."""
from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.dataset import (
    FEATURES,
    MIN_DIAS_HISTORICOS,
    construir_dataset,
)


def test_construir_dataset_con_datos_suficientes(dataset_csv):
    split = construir_dataset(dataset_csv)
    assert split.n_dias_totales == 60
    assert split.n_train + split.n_test == split.X_train.shape[0] + split.X_test.shape[0]
    assert split.X_train.shape[1] == len(FEATURES)
    assert split.X_test.shape[1] == len(FEATURES)
    assert split.n_test >= 3
    assert not np.isnan(split.X_train).any()
    assert not np.isnan(split.y_train).any()


def test_split_es_temporal_no_aleatorio(dataset_csv):
    split = construir_dataset(dataset_csv)
    fechas_train = split.df_full["fecha"].iloc[:split.n_train].tolist()
    max_train = max(fechas_train)
    for f_test in split.fechas_test:
        assert f_test > max_train, "split debe ser cronologico, no aleatorio"


def test_construir_dataset_csv_no_existe():
    with pytest.raises(FileNotFoundError):
        construir_dataset("/tmp/no_existe_dataset.csv")


def test_features_sin_nan(dataset_csv):
    split = construir_dataset(dataset_csv)
    assert not np.isnan(split.X_train).any(), "X_train no debe tener NaN"
    assert not np.isnan(split.X_test).any(), "X_test no debe tener NaN"
    assert not np.isnan(split.y_train).any(), "y_train no debe tener NaN"
    assert not np.isnan(split.y_test).any(), "y_test no debe tener NaN"


def test_dataset_tiene_columnas_fecha_y_kg(dataset_csv):
    split = construir_dataset(dataset_csv)
    assert "fecha" in split.df_full.columns
    assert "kg" in split.df_full.columns


def test_min_dias_historicos_mayor_que_cero():
    assert MIN_DIAS_HISTORICOS >= 14, "se necesita al menos lag_14"


def test_ratio_train_test_razonable(dataset_csv):
    split = construir_dataset(dataset_csv, test_ratio=0.15)
    total = split.n_train + split.n_test
    assert 0.10 <= split.n_test / total <= 0.25, "test_ratio ~15%"
