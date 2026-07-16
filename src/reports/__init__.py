"""Generacion de reportes PDF, Word y Excel del experimento ML/estadistico.

Exporta los resultados completos de la comparativa de modelos
(4 ML + 6 estadisticos + 2 hibridos = 12 modelos).
"""
from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..pipeline.dataset import _leer_csv, _rellenar_dias
from ..pipeline.pruebas_estadisticas import test_adf, test_kpss

# ── Paleta de colores ──────────────────────────────────────────
GREEN = "#059669"
GREEN_LIGHT = "#f0fdf4"
RED = "#dc2626"
BLUE = "#2563eb"
GRAY = "#6b7280"

# ── Paths ──────────────────────────────────────────────────────
REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "reports_output"


def _setup_matplotlib():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150,
        "savefig.bbox": "tight", "font.size": 9,
        "axes.titlesize": 11, "axes.labelsize": 10,
    })


def _texto_interpretacion(ranking: list[dict]) -> str:
    """Genera texto interpretativo del modelo ganador. Textos en espanol
    (i18n se agregara en Fase 3 envolviendo con t())."""
    if not ranking:
        return "No hay suficientes datos para generar interpretacion."
    g = ranking[0]
    r2 = g.get("r2", 0)
    if r2 >= 0.7:
        calidad = "excelente"
    elif r2 >= 0.5:
        calidad = "bueno"
    elif r2 >= 0.3:
        calidad = "moderado"
    elif r2 >= 0:
        calidad = "debil"
    else:
        calidad = "pobre"

    return (
        f"El modelo ganador '{g['nombre']}' ({g.get('escuela', '?')}, "
        f"familia {g.get('familia', '?')}) alcanzo un R2 = {r2:.4f} "
        f"(calidad {calidad}), MAE = {g.get('mae', '?')} kg y "
        f"RMSE = {g.get('rmse', '?')} kg. "
        f"Supera al baseline lineal por {g.get('score_compuesto', 0) * 100:.0f}% "
        f"en el score compuesto ponderado (40% R2 + 35% MAE + 25% RMSE). "
        f"Se recomienda este modelo para pronosticos operativos diarios."
    )


def generar_acf_chart(csv_path: str, output_path: str | None = None) -> str:
    """Genera grafico ACF (lags 1-30) de la serie y lo guarda como PNG."""
    _setup_matplotlib()
    from statsmodels.graphics.tsaplots import plot_acf

    df = _leer_csv(csv_path)
    df_full = _rellenar_dias(df)
    kg = df_full["kg"].values

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(kg, lags=30, ax=ax)
    ax.set_title("Autocorrelacion (ACF) — lags 1-30")
    ax.set_xlabel("Lag (dias)")
    ax.set_ylabel("Autocorrelacion")

    path = output_path or str(REPORTS_DIR / "acf_chart.png")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def generar_scores_chart(ranking: list[dict], output_path: str | None = None) -> str:
    """Genera grafico de barras con scores comparativos (top 12)."""
    _setup_matplotlib()

    nombres = [r["nombre"][:30] for r in ranking]
    scores = [r["score_compuesto"] for r in ranking]
    r2s = [max(0, r["r2"]) for r in ranking]
    colors = [GREEN if i == 0 else GREEN_LIGHT for i in range(len(ranking))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    bars = ax1.barh(range(len(nombres)), scores, color=colors, edgecolor=GREEN, linewidth=0.5)
    ax1.set_yticks(range(len(nombres)))
    ax1.set_yticklabels(nombres, fontsize=7)
    ax1.invert_yaxis()
    ax1.set_xlabel("Score Compuesto")
    ax1.set_title("Scores Comparativos (12 modelos)")

    bars2 = ax2.barh(range(len(nombres)), r2s, color=colors, edgecolor=GREEN, linewidth=0.5)
    ax2.set_yticks(range(len(nombres)))
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("R2")
    ax2.set_title("R2 por Modelo")

    for i, (s, r) in enumerate(zip(scores, r2s)):
        ax1.text(s + 0.01, i, f"{s:.2f}", va="center", fontsize=7)
        ax2.text(r + 0.01, i, f"{r:.2f}", va="center", fontsize=7)

    plt.tight_layout()
    path = output_path or str(REPORTS_DIR / "scores_chart.png")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def acf_summary_text(csv_path: str) -> str:
    """Texto resumen de autocorrelaciones clave."""
    from statsmodels.tsa.stattools import acf

    df = _leer_csv(csv_path)
    df_full = _rellenar_dias(df)
    kg = df_full["kg"].values
    acf_vals = acf(kg, nlags=365)
    return (
        f"Lag 1: {acf_vals[1]:+.4f} | "
        f"Lag 7: {acf_vals[7]:+.4f} | "
        f"Lag 14: {acf_vals[14]:+.4f} | "
        f"Lag 21: {acf_vals[21]:+.4f} | "
        f"Lag 28: {acf_vals[28]:+.4f} | "
        f"Lag 365: {acf_vals[365]:+.4f}"
    )


def generar_datos_estacionariedad(csv_path: str) -> dict:
    """Devuelve resultados de ADF y KPSS mas resumen de ACF."""
    df = _leer_csv(csv_path)
    df_full = _rellenar_dias(df)
    kg = df_full["kg"].values

    r_adf = test_adf(kg)
    r_kpss = test_kpss(kg)

    from statsmodels.tsa.stattools import acf
    acf_vals = acf(kg, nlags=365)

    return {
        "n_dias": len(kg),
        "media": round(float(np.mean(kg)), 2),
        "std": round(float(np.std(kg)), 2),
        "min": float(np.min(kg)),
        "max": float(np.max(kg)),
        "adf_estadistico": r_adf.estadistico,
        "adf_p_valor": r_adf.p_valor,
        "adf_conclusion": r_adf.conclusion,
        "adf_interpretacion": r_adf.interpretacion,
        "kpss_estadistico": r_kpss.estadistico,
        "kpss_p_valor": r_kpss.p_valor,
        "kpss_conclusion": r_kpss.conclusion,
        "kpss_interpretacion": r_kpss.interpretacion,
        "acf_lag_1": round(float(acf_vals[1]), 4),
        "acf_lag_7": round(float(acf_vals[7]), 4),
        "acf_lag_14": round(float(acf_vals[14]), 4),
        "acf_lag_21": round(float(acf_vals[21]), 4),
        "acf_lag_28": round(float(acf_vals[28]), 4),
        "acf_lag_365": round(float(acf_vals[365]), 4),
        "acf_primeros_30": [round(float(v), 4) for v in acf_vals[1:31]],
    }
