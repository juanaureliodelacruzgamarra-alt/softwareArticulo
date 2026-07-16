"""Persistencia del modelo ganador (joblib) con deteccion de cambios en datos.

Serializa el pipeline completo del modelo ganador (scikit-learn pipeline
con preprocesamiento) como best_model.pkl. Incluye hash del dataset para
detectar cambios y forzar reentrenamiento si es necesario.

Uso:
    from app.services.ml.persistencia import guardar_modelo, cargar_modelo

    guardar_modelo(modelo, metadatos, X_sample, y_sample)
    modelo, meta = cargar_modelo(X_actual, y_actual)
    if modelo is None:
        # Reentrenar
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

log = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
META_PATH = MODELS_DIR / "best_model_meta.json"


def _hash_dataset(X: np.ndarray, y: np.ndarray) -> str:
    """Genera hash SHA256 del dataset para detectar cambios."""
    h = hashlib.sha256()
    h.update(X.tobytes())
    h.update(y.tobytes())
    h.update(str(X.shape).encode())
    h.update(str(y.shape).encode())
    return h.hexdigest()


def guardar_modelo(
    modelo: Any,
    metadatos: dict,
    X: np.ndarray,
    y: np.ndarray,
    path: str | None = None,
) -> Path:
    """Persiste el modelo entrenado + metadatos + hash del dataset.

    Args:
        modelo: Pipeline scikit-learn entrenado.
        metadatos: dict con nombre, familia, metricas, fecha, etc.
        X: Features usadas para entrenar (para hash de deteccion de cambios).
        y: Target usado para entrenar.
        path: Ruta del archivo .pkl (default: models/best_model.pkl).
    """
    p = Path(path) if path else BEST_MODEL_PATH
    p.parent.mkdir(parents=True, exist_ok=True)

    dataset_hash = _hash_dataset(X, y)
    meta = {
        **metadatos,
        "dataset_hash": dataset_hash,
        "n_samples": len(y),
        "n_features": X.shape[1],
        "guardado_en": datetime.now().isoformat(),
        "archivo": str(p.name),
    }

    joblib.dump(modelo, p)

    meta_path = p.parent / "best_model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    log.info("Modelo guardado: %s (n=%d, hash=%s...)", p, len(y), dataset_hash[:12])
    return p


def cargar_modelo(
    X_actual: np.ndarray | None = None,
    y_actual: np.ndarray | None = None,
    path: str | None = None,
) -> tuple[Any | None, dict | None]:
    """Carga el modelo serializado con fallback a reentrenamiento.

    Si los datos cambiaron (hash diferente) o el archivo no existe,
    devuelve (None, None) para que el llamador reentrene.

    Args:
        X_actual: Features actuales para verificar hash (None = no verificar).
        y_actual: Target actual para verificar hash.
        path: Ruta del .pkl (default: models/best_model.pkl).

    Returns:
        (modelo, metadatos) si existe y el hash coincide, (None, None) si no.
    """
    p = Path(path) if path else BEST_MODEL_PATH

    if not p.exists():
        log.info("Modelo no encontrado en %s — requiere reentrenamiento", p)
        return None, None

    meta_path = p.parent / "best_model_meta.json"
    if not meta_path.exists():
        log.warning("Metadatos no encontrados — cargando modelo sin verificacion")
        modelo = joblib.load(p)
        return modelo, None

    meta = json.loads(meta_path.read_text())

    if X_actual is not None and y_actual is not None:
        current_hash = _hash_dataset(X_actual, y_actual)
        stored_hash = meta.get("dataset_hash", "")
        if current_hash != stored_hash:
            log.info(
                "Dataset cambio (hash %s... != %s...) — requiere reentrenamiento",
                current_hash[:12], stored_hash[:12],
            )
            return None, None

    modelo = joblib.load(p)
    log.info("Modelo cargado de %s (guardado %s)", p, meta.get("guardado_en", "?"))
    return modelo, meta


def ruta_modelo() -> Path:
    """Devuelve la ruta donde se guarda/espera el modelo."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return BEST_MODEL_PATH


__all__ = ["guardar_modelo", "cargar_modelo", "ruta_modelo"]
