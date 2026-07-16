"""Pruebas estadisticas robustas aplicadas a los residuos y a las series
temporales — necesarias para validar la calidad de un modelo de forecast
mas alla del R²/MAE crudos.

Metricas y tests implementados:

  A) SOBRE LA SERIE ORIGINAL
     1. ADF (Augmented Dickey-Fuller)   → estacionariedad
     2. KPSS                             → estacionariedad complementaria

  B) SOBRE LOS RESIDUOS (y_test - y_pred) DEL MEJOR MODELO
     3. Ljung-Box (Q)      → los residuos son ruido blanco (autocorrelacion)
     4. Shapiro-Wilk       → los residuos son normales
     5. Durbin-Watson      → autocorrelacion de residuos de primer orden

  C) COMPARANDO DOS MODELOS
     6. Diebold-Mariano   → diferencia de forecast es estadisticamente
                             significativa (mejor modelo real vs suerte)

  D) METRICAS ADICIONALES POR MODELO
     7. MSE                                 → error cuadratico medio
     8. MASE (Mean Absolute Scaled Error)   → escala-independiente
     9. sMAPE (symmetric MAPE)              → simetrico, robusto a ceros
    10. Theil's U                           → ratio vs naive baseline
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class ResultadoPrueba:
    """Contenedor uniforme para cualquier prueba estadistica."""
    nombre: str
    estadistico: float
    p_valor: float | None
    hipotesis_nula: str
    conclusion: str          # "rechaza" | "no_rechaza" | "no_aplicable"
    interpretacion: str
    detalle: dict = None       # type: ignore[assignment]


_ALPHA = 0.05  # nivel de significancia estandar


# ==============================================================
# A. Tests sobre la serie original
# ==============================================================

def test_adf(y: np.ndarray) -> ResultadoPrueba:
    """Augmented Dickey-Fuller. H0: la serie tiene raiz unitaria (NO estacionaria).
    Rechazar H0 (p < 0.05) → la serie ES estacionaria.
    """
    from statsmodels.tsa.stattools import adfuller
    try:
        stat, p, *_ = adfuller(y, autolag="AIC")
        rechaza = p < _ALPHA
        interp = (
            f"La serie ES estacionaria (p={p:.4f} < 0.05) — no requiere "
            f"diferenciacion, los modelos AR pueden aplicarse directamente."
            if rechaza else
            f"La serie NO es estacionaria (p={p:.4f} >= 0.05) — hay tendencia "
            f"o cambio de nivel. Los modelos deben diferenciar (d>=1)."
        )
        return ResultadoPrueba(
            nombre="ADF (Augmented Dickey-Fuller)",
            estadistico=round(float(stat), 4), p_valor=round(float(p), 4),
            hipotesis_nula="La serie tiene raíz unitaria (no estacionaria)",
            conclusion="rechaza" if rechaza else "no_rechaza",
            interpretacion=interp,
        )
    except Exception as e:
        log.warning("ADF fallo: %s", e)
        return _prueba_no_aplicable("ADF", str(e))


def test_kpss(y: np.ndarray) -> ResultadoPrueba:
    """KPSS. H0: la serie es estacionaria (opuesto a ADF!).
    Complementa ADF — juntos dan diagnostico robusto.
    Rechazar H0 (p < 0.05) → la serie NO es estacionaria.
    """
    from statsmodels.tsa.stattools import kpss
    import warnings as w
    with w.catch_warnings():
        w.simplefilter("ignore")
        try:
            stat, p, *_ = kpss(y, regression="c", nlags="auto")
            rechaza = p < _ALPHA
            interp = (
                f"La serie NO es estacionaria (KPSS rechaza H0, p={p:.4f}). "
                f"Consistente con ADF si tambien apunta a no estacionariedad."
                if rechaza else
                f"La serie ES estacionaria (KPSS no rechaza H0, p={p:.4f}). "
                f"Los modelos AR pueden usarse sin diferenciar."
            )
            return ResultadoPrueba(
                nombre="KPSS",
                estadistico=round(float(stat), 4), p_valor=round(float(p), 4),
                hipotesis_nula="La serie es estacionaria",
                conclusion="rechaza" if rechaza else "no_rechaza",
                interpretacion=interp,
            )
        except Exception as e:
            return _prueba_no_aplicable("KPSS", str(e))


# ==============================================================
# B. Tests sobre los residuos del mejor modelo
# ==============================================================

def test_ljung_box(residuos: np.ndarray, lags: int = 10) -> ResultadoPrueba:
    """Ljung-Box Q-statistic sobre lags de la autocorrelacion. H0: los
    residuos son ruido blanco (no hay autocorrelacion en los primeros `lags`).
    Rechazar (p < 0.05) → el modelo dejo estructura sin capturar → mal signo.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    try:
        lags_efectivo = min(lags, max(1, len(residuos) // 5))
        res = acorr_ljungbox(residuos, lags=[lags_efectivo], return_df=True)
        stat = float(res["lb_stat"].iloc[0])
        p = float(res["lb_pvalue"].iloc[0])
        rechaza = p < _ALPHA
        interp = (
            f"Los residuos MUESTRAN autocorrelacion (p={p:.4f} < 0.05, "
            f"lags={lags_efectivo}) — el modelo dejo estructura temporal sin "
            f"capturar. Se recomienda subir el orden AR/MA."
            if rechaza else
            f"Los residuos son ruido blanco (p={p:.4f} >= 0.05, "
            f"lags={lags_efectivo}) — el modelo capturo la dinamica temporal "
            f"correctamente. VALIDACION OK."
        )
        return ResultadoPrueba(
            nombre=f"Ljung-Box (lags={lags_efectivo})",
            estadistico=round(stat, 4), p_valor=round(p, 4),
            hipotesis_nula="Residuos son ruido blanco (sin autocorrelacion)",
            conclusion="rechaza" if rechaza else "no_rechaza",
            interpretacion=interp,
        )
    except Exception as e:
        return _prueba_no_aplicable("Ljung-Box", str(e))


def test_shapiro_wilk(residuos: np.ndarray) -> ResultadoPrueba:
    """Shapiro-Wilk. H0: los residuos siguen distribucion normal.
    Rechazar → residuos no-normales → intervalos de prediccion parametricos
    (95% ±1.96σ) NO son validos, hay que usar bootstrap."""
    from scipy import stats
    try:
        # Shapiro requiere >= 3 y <= 5000 observaciones
        muestra = residuos[:5000] if len(residuos) > 5000 else residuos
        if len(muestra) < 3:
            return _prueba_no_aplicable(
                "Shapiro-Wilk", "requiere >=3 observaciones",
            )
        stat, p = stats.shapiro(muestra)
        rechaza = float(p) < _ALPHA
        interp = (
            f"Los residuos NO son normales (p={p:.4f} < 0.05) — los "
            f"intervalos de prediccion parametricos son sospechosos, usar "
            f"bootstrap."
            if rechaza else
            f"Los residuos son consistentes con normalidad (p={p:.4f} >= 0.05) "
            f"— intervalos de prediccion ±1.96σ son validos."
        )
        return ResultadoPrueba(
            nombre="Shapiro-Wilk",
            estadistico=round(float(stat), 4), p_valor=round(float(p), 4),
            hipotesis_nula="Residuos siguen distribución normal",
            conclusion="rechaza" if rechaza else "no_rechaza",
            interpretacion=interp,
        )
    except Exception as e:
        return _prueba_no_aplicable("Shapiro-Wilk", str(e))


def test_durbin_watson(residuos: np.ndarray) -> ResultadoPrueba:
    """Durbin-Watson: estadistico entre 0 y 4.
      DW ≈ 2  → sin autocorrelacion de primer orden (OK)
      DW < 1.5 → autocorrelacion positiva
      DW > 2.5 → autocorrelacion negativa
    NO tiene p-value directo. Se interpreta por el valor."""
    try:
        from statsmodels.stats.stattools import durbin_watson
        dw = float(durbin_watson(residuos))
        if 1.5 <= dw <= 2.5:
            conc = "no_rechaza"
            interp = f"DW={dw:.3f} ∈ [1.5, 2.5] — sin autocorrelacion de primer orden. OK."
        elif dw < 1.5:
            conc = "rechaza"
            interp = f"DW={dw:.3f} < 1.5 — autocorrelacion POSITIVA de residuos. El modelo subestima cambios."
        else:
            conc = "rechaza"
            interp = f"DW={dw:.3f} > 2.5 — autocorrelacion NEGATIVA de residuos. El modelo sobrecorrige."
        return ResultadoPrueba(
            nombre="Durbin-Watson",
            estadistico=round(dw, 4), p_valor=None,
            hipotesis_nula="Sin autocorrelacion de primer orden (DW≈2)",
            conclusion=conc, interpretacion=interp,
        )
    except Exception as e:
        return _prueba_no_aplicable("Durbin-Watson", str(e))


# ==============================================================
# C. Comparacion entre dos modelos: Diebold-Mariano
# ==============================================================

def test_diebold_mariano(
    y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray,
    nombre_a: str, nombre_b: str,
) -> ResultadoPrueba:
    """Diebold-Mariano: prueba si la diferencia de MSE entre dos forecasts
    es estadisticamente significativa. H0: los dos modelos son igual de
    precisos.

    Rechazar (p < 0.05) → el modelo A y B tienen precision distinta →
    la victoria del ganador NO es suerte.

    Implementacion basada en Diebold & Mariano (1995), simplificada para
    horizonte h=1 con varianza HAC.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred_a = np.asarray(y_pred_a, dtype=float)
    y_pred_b = np.asarray(y_pred_b, dtype=float)
    try:
        e_a = y_true - y_pred_a
        e_b = y_true - y_pred_b
        d = e_a**2 - e_b**2  # loss diferencial (MSE)
        n = len(d)
        if n < 3:
            return _prueba_no_aplicable("Diebold-Mariano", "n < 3")
        d_mean = float(np.mean(d))
        d_var = float(np.var(d, ddof=1))
        if d_var < 1e-12:
            return _prueba_no_aplicable("Diebold-Mariano", "varianza nula")
        # Estadistico DM ~ N(0,1) bajo H0
        dm = d_mean / np.sqrt(d_var / n)
        # p-value dos colas usando distribucion t con n-1 gl (mas conservador
        # que la normal en n chico)
        from scipy import stats
        p = float(2.0 * (1.0 - stats.t.cdf(abs(dm), df=n - 1)))
        rechaza = p < _ALPHA

        if d_mean > 0:
            mejor = nombre_b
            peor = nombre_a
        else:
            mejor = nombre_a
            peor = nombre_b

        interp = (
            f"La ventaja de '{mejor}' sobre '{peor}' ES estadisticamente "
            f"significativa (p={p:.4f} < 0.05) — no es fruto del azar."
            if rechaza else
            f"NO hay diferencia estadistica significativa entre '{nombre_a}' y "
            f"'{nombre_b}' (p={p:.4f} >= 0.05) — sus precisiones son "
            f"equivalentes para este tamaño de muestra."
        )
        return ResultadoPrueba(
            nombre=f"Diebold-Mariano: {nombre_a} vs {nombre_b}",
            estadistico=round(float(dm), 4), p_valor=round(p, 4),
            hipotesis_nula=f"'{nombre_a}' y '{nombre_b}' tienen igual precisión (MSE)",
            conclusion="rechaza" if rechaza else "no_rechaza",
            interpretacion=interp,
            detalle={"modelo_a": nombre_a, "modelo_b": nombre_b,
                     "mse_a": round(float(np.mean(e_a**2)), 2),
                     "mse_b": round(float(np.mean(e_b**2)), 2)},
        )
    except Exception as e:
        return _prueba_no_aplicable("Diebold-Mariano", str(e))


# ==============================================================
# D. Metricas adicionales por modelo
# ==============================================================

def metricas_adicionales(
    y_train: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, periodo: int = 7,
) -> dict[str, float]:
    """Calcula metricas extra por modelo. Se llaman DESPUES de haber calculado
    MAE/RMSE/R² para complementar el ranking con:

      - MSE: error cuadratico crudo (kg²)
      - MASE: MAE relativo al MAE del seasonal-naive baseline. MASE < 1 → mejor
              que naive. Escala-independiente, ideal para el tesis.
      - sMAPE: (2·|y - ŷ|) / (|y| + |ŷ|), simetrico, evita el problema del
               MAPE con ceros.
      - Theil's U: RMSE_modelo / RMSE_naive. U < 1 → supera al naive.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    mse = float(np.mean((y_true - y_pred) ** 2))

    # sMAPE
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > 1e-6
    smape = float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100) if mask.any() else 0.0

    # MASE: MAE del modelo dividido por el MAE del seasonal-naive baseline
    # en el training set. Bug corregido: usar y[t] - y[t-periodo] (offset),
    # no np.diff(n=periodo) que es la periodo-esima derivada finita.
    if len(y_train) > periodo:
        naive_error_train = np.abs(y_train[periodo:] - y_train[:-periodo])
        mae_naive = float(np.mean(naive_error_train))
    else:
        mae_naive = 0.0
    mae_modelo = float(np.mean(np.abs(y_true - y_pred)))
    if mae_naive < 1e-6:
        # Baseline naive perfecto o dataset muy chico: mase indefinido.
        # Convencion: 0 si el modelo tambien es perfecto, inf si no.
        mase = 0.0 if mae_modelo < 1e-6 else float("inf")
    else:
        mase = mae_modelo / mae_naive

    # Theil's U (vs naive "manana igual que hoy")
    y_naive = np.roll(y_true, 1)
    y_naive[0] = y_train[-1] if len(y_train) else y_true[0]
    rmse_naive = float(np.sqrt(np.mean((y_true - y_naive) ** 2)))
    rmse_modelo = float(np.sqrt(mse))
    theil_u = rmse_modelo / rmse_naive if rmse_naive > 1e-6 else float("inf")

    return {
        "mse_kg2": round(mse, 2),
        "smape_pct": round(smape, 2),
        "mase": round(mase, 6),   # MASE puede ser muy pequeño con dataset chico
        "theil_u": round(theil_u, 4),
    }


# ==============================================================
# Helper interno
# ==============================================================

def _prueba_no_aplicable(nombre: str, razon: str) -> ResultadoPrueba:
    return ResultadoPrueba(
        nombre=nombre, estadistico=0.0, p_valor=None,
        hipotesis_nula="—",
        conclusion="no_aplicable",
        interpretacion=f"Prueba no aplicable: {razon}",
    )
