"""Tests for model persistence module."""
from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.persistencia import (
    guardar_modelo, cargar_modelo, ruta_modelo, _hash_dataset,
)


def test_hash_dataset_different_data():
    X1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    y1 = np.array([5.0, 6.0])
    X2 = np.array([[1.0, 2.0], [3.0, 5.0]])
    y2 = np.array([5.0, 6.0])
    assert _hash_dataset(X1, y1) != _hash_dataset(X2, y2)


def test_hash_dataset_same_data():
    X = np.array([[1.0, 2.0]])
    y = np.array([3.0])
    assert _hash_dataset(X, y) == _hash_dataset(X.copy(), y.copy())


def test_guardar_y_cargar_modelo(tmp_path):
    from sklearn.linear_model import Ridge
    modelo = Ridge(alpha=1.0)
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    modelo.fit(X, y)

    pkl_path = str(tmp_path / "test_model.pkl")
    meta = {"nombre": "TestModel", "r2": 0.95}

    guardar_modelo(modelo, meta, X, y, path=pkl_path)
    import os
    assert os.path.exists(pkl_path)
    meta_path = tmp_path / "best_model_meta.json"
    assert os.path.exists(str(meta_path))

    loaded_model, loaded_meta = cargar_modelo(X, y, path=pkl_path)
    assert loaded_model is not None
    assert loaded_meta is not None
    assert loaded_meta["nombre"] == "TestModel"
    pred = loaded_model.predict(np.array([[4.0]]))
    assert abs(pred[0] - 6.67) < 0.5  # Ridge alpha=1 regulariza el slope


def test_cargar_modelo_sin_archivo(tmp_path):
    model, meta = cargar_modelo(path=str(tmp_path / "nonexistent.pkl"))
    assert model is None
    assert meta is None


def test_cargar_modelo_sin_verificacion(tmp_path):
    from sklearn.linear_model import Ridge
    modelo = Ridge(alpha=1.0)
    X = np.array([[1.0], [2.0]])
    y = np.array([2.0, 4.0])
    modelo.fit(X, y)
    pkl_path = str(tmp_path / "model.pkl")
    guardar_modelo(modelo, {"n": 2}, X, y, path=pkl_path)
    loaded, _ = cargar_modelo(path=pkl_path)
    assert loaded is not None


def test_ruta_modelo_crea_directorio(tmp_path, monkeypatch):
    from src.pipeline import persistencia
    monkeypatch.setattr(persistencia, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(persistencia, "BEST_MODEL_PATH", tmp_path / "models" / "best.pkl")
    ruta = ruta_modelo()
    assert ruta.parent.exists()
