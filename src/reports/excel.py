"""Generacion de reporte Excel con 4 hojas."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

GREEN = "059669"
GREEN_LIGHT = "f0fdf4"
WHITE = "FFFFFF"
GRAY = "6b7280"


def generar_excel(
    comparativa: dict,
    validacion: dict,
    datos_estacionariedad: dict | None = None,
    csv_path: str = "",
    output_path: str | None = None,
) -> str:
    """Genera archivo Excel con 4 hojas: tabla comparativa, CV,
    hiperparametros y pruebas estadisticas."""
    from . import REPORTS_DIR

    p = Path(output_path) if output_path else REPORTS_DIR / "resultados.xlsx"
    p.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    header_font = Font(bold=True, color=WHITE, size=11)
    header_fill = PatternFill(start_color=GREEN, end_color=GREEN, fill_type="solid")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    green_fill = PatternFill(start_color=GREEN_LIGHT, end_color=GREEN_LIGHT, fill_type="solid")

    def _estilo_header(ws, row, cols):
        for c in range(1, cols + 1):
            cell = ws.cell(row=row, column=c)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
            cell.border = thin_border

    # ── Hoja 0: Portada ────────────────────────────────────────
    ws0 = wb.active
    ws0.title = "Portada"
    ws0.merge_cells("A1:F1")
    ws0.cell(row=1, column=1, value="Reporte de Modelos ML y Validacion Estadistica").font = Font(bold=True, size=16, color=GREEN)
    ws0.cell(row=3, column=1, value=f"Fecha: {date.today().isoformat()}").font = Font(size=11)
    ds = validacion.get("dataset", {})
    ws0.cell(row=5, column=1, value="Dataset").font = Font(bold=True, size=12)
    ws0.cell(row=6, column=1, value=f"Fuente: Kaggle Store Item Demand Forecasting Challenge")
    ws0.cell(row=7, column=1, value=f"Serie: Store 2, Item 28")
    ws0.cell(row=8, column=1, value=f"Dias totales: {ds.get('n_total', '?')}")
    ws0.cell(row=9, column=1, value=f"Rango: {ds.get('fecha_inicio', '?')} a {ds.get('fecha_fin', '?')}")
    ws0.cell(row=10, column=1, value=f"Train: {ds.get('n_train', '?')} | Test: {ds.get('n_test', '?')}")

    if datos_estacionariedad:
        ws0.cell(row=12, column=1, value="Diagnostico de Estacionariedad").font = Font(bold=True, size=12)
        ws0.cell(row=13, column=1, value=f"ADF: estadistico={datos_estacionariedad['adf_estadistico']}, p={datos_estacionariedad['adf_p_valor']}, conclusion={datos_estacionariedad['adf_conclusion']}")
        ws0.cell(row=14, column=1, value=f"KPSS: estadistico={datos_estacionariedad['kpss_estadistico']}, p={datos_estacionariedad['kpss_p_valor']}, conclusion={datos_estacionariedad['kpss_conclusion']}")

    for c in range(1, 7):
        ws0.column_dimensions[get_column_letter(c)].width = 20

    # ── Hoja 1: Tabla Comparativa ──────────────────────────────
    ws1 = wb.create_sheet("Tabla Comparativa")
    headers = ["Pos", "Modelo", "Escuela", "Familia", "MAE (kg)", "RMSE (kg)",
               "R2", "MAPE %", "Score", "MSE", "MASE", "sMAPE", "Theil's U"]
    for c, h in enumerate(headers, 1):
        ws1.cell(row=1, column=c, value=h)
    _estilo_header(ws1, 1, len(headers))

    ranking = validacion.get("ranking_unificado", [])
    for i, r in enumerate(ranking, 1):
        extra = r.get("metricas_extra", {})
        row = [i, r["nombre"], r["escuela"], r["familia"],
               r["mae"], r["rmse"], r["r2"], r["mape_pct"],
               r["score_compuesto"],
               extra.get("mse_kg2", ""), extra.get("mase", ""),
               extra.get("smape_pct", ""), extra.get("theil_u", "")]
        for c, v in enumerate(row, 1):
            cell = ws1.cell(row=i + 1, column=c, value=v)
            cell.border = thin_border
            if i == 1:
                cell.fill = green_fill

    for c in range(1, len(headers) + 1):
        ws1.column_dimensions[get_column_letter(c)].width = 18
    ws1.column_dimensions["B"].width = 35

    # ── Hoja 2: Cross-Validation ───────────────────────────────
    ws2 = wb.create_sheet("Cross-Validation")
    cv_headers = ["Modelo", "MAE mean", "MAE std", "RMSE mean", "RMSE std",
                  "R2 mean", "R2 std", "Folds"]
    for c, h in enumerate(cv_headers, 1):
        ws2.cell(row=1, column=c, value=h)
    _estilo_header(ws2, 1, len(cv_headers))
    cv_data = validacion.get("cross_validation", {}).get("por_modelo", {})
    for i, (nombre, s) in enumerate(cv_data.items(), 1):
        row = [nombre, s.get("mae_mean"), s.get("mae_std"),
               s.get("rmse_mean"), s.get("rmse_std"),
               s.get("r2_mean"), s.get("r2_std"), s.get("n_folds")]
        for c, v in enumerate(row, 1):
            ws2.cell(row=i + 1, column=c, value=v).border = thin_border
    for c in range(1, len(cv_headers) + 1):
        ws2.column_dimensions[get_column_letter(c)].width = 18

    # ── Hoja 3: Hiperparametros ────────────────────────────────
    ws3 = wb.create_sheet("Hiperparametros")
    hp_headers = ["Modelo", "Familia", "Hiperparametros"]
    for c, h in enumerate(hp_headers, 1):
        ws3.cell(row=1, column=c, value=h)
    _estilo_header(ws3, 1, len(hp_headers))
    for i, r in enumerate(ranking, 1):
        hp = json.dumps(r.get("hiperparametros", {}), ensure_ascii=False)
        for c, v in enumerate([r["nombre"], r["familia"], hp], 1):
            ws3.cell(row=i + 1, column=c, value=v).border = thin_border
    ws3.column_dimensions["C"].width = 60

    # ── Hoja 4: Pruebas Estadisticas ───────────────────────────
    ws4 = wb.create_sheet("Pruebas Estadisticas")
    test_headers = ["Prueba", "Estadistico", "p-valor", "Hipotesis Nula",
                    "Conclusion", "Interpretacion"]
    for c, h in enumerate(test_headers, 1):
        ws4.cell(row=1, column=c, value=h)
    _estilo_header(ws4, 1, len(test_headers))

    row_idx = 2
    tests = validacion.get("tests_estadisticos", {})

    # ACF como fila adicional
    if datos_estacionariedad:
        acf_row = [
            "Autocorrelacion (ACF)",
            "",
            "",
            "Autocorrelacion de la serie en lags clave",
            "",
            f"lag1={datos_estacionariedad['acf_lag_1']}, "
            f"lag7={datos_estacionariedad['acf_lag_7']}, "
            f"lag14={datos_estacionariedad['acf_lag_14']}, "
            f"lag21={datos_estacionariedad['acf_lag_21']}, "
            f"lag28={datos_estacionariedad['acf_lag_28']}, "
            f"lag365={datos_estacionariedad['acf_lag_365']}",
        ]
        for c, v in enumerate(acf_row, 1):
            ws4.cell(row=row_idx, column=c, value=str(v)).border = thin_border
        row_idx += 1

    for grupo in ["serie_original", "residuos_ganador", "diebold_mariano"]:
        for t in tests.get(grupo, []):
            row_data = [
                t.get("nombre", ""), t.get("estadistico", ""),
                t.get("p_valor", ""), t.get("hipotesis_nula", ""),
                t.get("conclusion", ""), t.get("interpretacion", ""),
            ]
            for c, v in enumerate(row_data, 1):
                ws4.cell(row=row_idx, column=c, value=str(v)).border = thin_border
            row_idx += 1

    ws4.column_dimensions["A"].width = 45
    ws4.column_dimensions["D"].width = 50
    ws4.column_dimensions["F"].width = 60

    wb.save(str(p))
    return str(p)
