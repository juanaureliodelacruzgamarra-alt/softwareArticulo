"""API publica del modulo ML.

Compone: dataset → entrenamiento 4 modelos → ranking → forecast → diagnostico.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from .dataset import (
    FEATURES,
    MIN_DIAS_HISTORICOS,
    DatasetSplit,
    construir_fila_forecast,
)
from .modelos import ResultadoModelo, entrenar_todos, rankear

log = logging.getLogger(__name__)


class MLError(Exception):
    """Error generico al ejecutar la comparativa."""


class DatosInsuficientes(MLError):
    """No hay suficientes dias de historia para entrenar modelos utiles."""


def limpiar_cache() -> None:
    """No-op: no hay cache en esta version standalone."""


def disponible() -> bool:
    """El modulo ML esta siempre disponible."""
    return True


def _forecast_multi_step(
    modelo, df_historia: pd.DataFrame, dias: int,
) -> list[dict[str, Any]]:
    """Predice `dias` dias hacia adelante iterativamente: predice el dia 1,
    lo anexa a la historia, calcula features del dia 2, y asi sucesivamente.

    Nota tesis: este approach es "recursive multi-step forecasting". El error
    se acumula con el horizonte — por eso el dashboard solo muestra 7 dias.
    """
    historia = df_historia[["fecha", "kg"]].copy()
    ultima_fecha = historia["fecha"].max()
    predicciones = []
    for i in range(1, dias + 1):
        fecha_target = ultima_fecha + timedelta(days=i)
        X = construir_fila_forecast(historia, fecha_target)
        y_pred = float(modelo.predict(X)[0])
        y_pred = max(0.0, y_pred)  # nunca negativo
        predicciones.append({"fecha": fecha_target.isoformat(), "kg": round(y_pred, 2)})
        historia = pd.concat([
            historia,
            pd.DataFrame([{"fecha": fecha_target, "kg": y_pred}]),
        ], ignore_index=True)
    return predicciones


def _construir_diagnostico(ranking: list[ResultadoModelo]) -> dict[str, Any]:
    """Genera el diagnostico ejecutivo textual comparando el 1er con el 2do."""
    if not ranking:
        return {"veredicto": "sin_datos", "texto": "Sin resultados."}

    ganador = ranking[0]
    baseline = next((r for r in ranking if r.familia == "lineal"), ranking[-1])
    mejora_mae_pct = (
        (baseline.mae - ganador.mae) / baseline.mae * 100
        if baseline.mae > 0 else 0.0
    )

    interpretacion_r2 = _interpretar_r2(ganador.r2)

    if len(ranking) >= 2:
        segundo = ranking[1]
        diff = ganador.score_compuesto - segundo.score_compuesto
        if diff < 0.05:
            confianza = "moderada"
            comentario_diff = (
                f"La ventaja sobre el segundo lugar ({segundo.nombre}) es "
                f"estrecha ({diff:.3f} en score compuesto) — vale la pena "
                f"reevaluar con mas datos historicos."
            )
        else:
            confianza = "alta"
            comentario_diff = (
                f"Supera con margen claro al segundo lugar ({segundo.nombre}, "
                f"score {segundo.score_compuesto:.3f})."
            )
    else:
        confianza = "baja"
        comentario_diff = ""

    texto = (
        f"El modelo **{ganador.nombre}** ({ganador.familia.replace('_', ' ')}) "
        f"es el mas apto para pronosticar el volumen diario de beneficio del "
        f"camal, con R²={ganador.r2:.3f} ({interpretacion_r2}), "
        f"MAE={ganador.mae:.1f} kg y RMSE={ganador.rmse:.1f} kg sobre el "
        f"conjunto de prueba. {comentario_diff} "
    )
    if mejora_mae_pct > 5:
        texto += (
            f"Reduce el error absoluto medio en {mejora_mae_pct:.1f}% respecto "
            f"al baseline de regresion lineal, evidenciando que la no linealidad "
            f"aporta valor real en este dataset."
        )
    elif mejora_mae_pct < -5:
        texto += (
            f"NOTA: no supera al baseline de regresion lineal en MAE — el "
            f"volumen diario del camal podria estar dominado por dinamica "
            f"lineal simple con esta cantidad de datos."
        )
    else:
        texto += (
            "Su ventaja sobre el baseline lineal es marginal — con este "
            "volumen historico ambos enfoques son practicamente equivalentes."
        )

    return {
        "veredicto": "ok",
        "ganador": ganador.nombre,
        "ganador_familia": ganador.familia,
        "confianza": confianza,
        "mejora_mae_vs_baseline_pct": round(mejora_mae_pct, 1),
        "interpretacion_r2": interpretacion_r2,
        "texto": texto,
    }


def _interpretar_r2(r2: float) -> str:
    if r2 >= 0.85: return "excelente ajuste"
    if r2 >= 0.70: return "buen ajuste"
    if r2 >= 0.50: return "ajuste moderado"
    if r2 >= 0.30: return "ajuste pobre"
    if r2 >= 0.0:  return "ajuste muy pobre"
    return "peor que el promedio historico"


def generar_comparativa(split: DatasetSplit) -> dict[str, Any]:
    """Punto de entrada unico. Devuelve un dict serializable con: dataset,
    resultados de los 4 modelos, ranking, forecast 7 dias, y diagnostico."""
    hoy_iso = date.today().isoformat()

    resultados = entrenar_todos(
        split.X_train, split.y_train, split.X_test, split.y_test,
    )
    ranking = rankear(resultados)
    ganador = ranking[0]

    # Forecast 7 dias del modelo ganador, alimentado con la serie completa
    # (train+test) para maxima informacion.
    df_serie = split.df_full[["fecha", "kg"]]
    forecast = _forecast_multi_step(ganador.modelo_entrenado, df_serie, dias=7)

    # Serie real recientes (ultimos 30 dias) para el grafico "real vs predicho"
    ultimos_30 = split.df_full.tail(30)
    serie_real = [
        {"fecha": r["fecha"].isoformat(), "kg": round(float(r["kg"]), 2)}
        for _, r in ultimos_30.iterrows()
    ]

    # Predicciones en el conjunto de test, alineadas a fechas
    predicciones_test_por_modelo = {}
    for r in ranking:
        predicciones_test_por_modelo[r.nombre] = [
            {"fecha": f.isoformat(), "kg_pred": p, "kg_real": round(float(y), 2)}
            for f, p, y in zip(split.fechas_test, r.prediccion_test, split.y_test)
        ]

    payload = {
        "fecha_analisis": hoy_iso,
        "problema": (
            "Pronostico del volumen diario (kg totales por dia) "
            "para planificacion operativa."
        ),
        "features_usadas": FEATURES,
        "dataset": {
            "dias_historicos": split.n_dias_totales,
            "filas_utilizables": split.n_train + split.n_test,
            "n_train": split.n_train,
            "n_test": split.n_test,
            "min_dias_requeridos": MIN_DIAS_HISTORICOS,
            "fecha_inicio": split.df_full["fecha"].min().isoformat(),
            "fecha_fin": split.df_full["fecha"].max().isoformat(),
            "kg_promedio_diario": round(float(np.mean(np.concatenate([
                split.y_train, split.y_test,
            ]))), 2),
        },
        "ranking": [
            {
                "posicion": i + 1,
                "nombre": r.nombre,
                "familia": r.familia,
                "hiperparametros": r.hiperparametros,
                "score_compuesto": r.score_compuesto,
                "metricas": {
                    "mae_kg": r.mae,
                    "rmse_kg": r.rmse,
                    "r2": r.r2,
                    "mape_pct": r.mape_pct,
                },
                "tiempo_entrenamiento_ms": r.entrenamiento_ms,
            }
            for i, r in enumerate(ranking)
        ],
        "diagnostico": _construir_diagnostico(ranking),
        "forecast_7_dias": forecast,
        "serie_real_ultimos_30": serie_real,
        "predicciones_test": predicciones_test_por_modelo,
    }

    log.info(
        "orquestador: ganador=%s r2=%.3f (dataset n=%d)",
        ganador.nombre, ganador.r2, split.n_train + split.n_test,
    )
    return payload
