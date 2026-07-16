"""Generacion de reporte Word (docx)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

GREEN_HEX = "059669"


def generar_docx(
    comparativa: dict,
    validacion: dict,
    chart_scores_path: str = "",
    chart_acf_path: str = "",
    datos_estacionariedad: dict | None = None,
    output_path: str | None = None,
) -> str:
    """Genera documento Word con tabla comparativa, interpretacion,
    CV, pruebas estadisticas y diagnostico de estacionariedad."""
    from . import REPORTS_DIR, _texto_interpretacion

    p = Path(output_path) if output_path else REPORTS_DIR / "resultados.docx"
    p.parent.mkdir(parents=True, exist_ok=True)

    doc = docx.Document()
    style = doc.styles["Normal"]
    style.font.size = Pt(10)
    style.font.name = "Calibri"

    # ── Portada ────────────────────────────────────────────────
    titulo = doc.add_heading("Reporte de Modelos ML y Validacion Estadistica", 0)
    for run in titulo.runs:
        run.font.color.rgb = RGBColor(0x05, 0x96, 0x69)

    doc.add_paragraph(f"Fecha: {date.today().isoformat()}")
    doc.add_paragraph("")

    ds = validacion.get("dataset", {})
    doc.add_heading("Dataset", 1)
    doc.add_paragraph(f"Fuente: Kaggle — Store Item Demand Forecasting Challenge")
    doc.add_paragraph(f"Serie: Store 2, Item 28")
    doc.add_paragraph(f"Dias totales: {ds.get('n_total', '?')}")
    doc.add_paragraph(f"Rango: {ds.get('fecha_inicio', '?')} → {ds.get('fecha_fin', '?')}")
    doc.add_paragraph(f"Train: {ds.get('n_train', '?')} | Test: {ds.get('n_test', '?')}")

    # ── Diagnostico de Estacionariedad ─────────────────────────
    if datos_estacionariedad:
        doc.add_heading("Diagnostico de Estacionariedad y Autocorrelacion", 1)
        de = datos_estacionariedad
        doc.add_paragraph(
            f"ADF (Augmented Dickey-Fuller): estadistico = {de['adf_estadistico']}, "
            f"p-valor = {de['adf_p_valor']}. Conclusion: {de['adf_conclusion']}.",
            style="List Bullet",
        )
        doc.add_paragraph(de["adf_interpretacion"])
        doc.add_paragraph(
            f"KPSS: estadistico = {de['kpss_estadistico']}, "
            f"p-valor = {de['kpss_p_valor']}. Conclusion: {de['kpss_conclusion']}.",
            style="List Bullet",
        )
        doc.add_paragraph(de["kpss_interpretacion"])
        doc.add_paragraph("")
        doc.add_paragraph(
            f"Autocorrelacion (ACF) en lags clave: "
            f"lag_1 = {de['acf_lag_1']}, "
            f"lag_7 = {de['acf_lag_7']}, "
            f"lag_14 = {de['acf_lag_14']}, "
            f"lag_21 = {de['acf_lag_21']}, "
            f"lag_28 = {de['acf_lag_28']}, "
            f"lag_365 = {de['acf_lag_365']}",
            style="List Bullet",
        )
        doc.add_paragraph(
            "La estacionalidad semanal es muy fuerte (ACF lag 7 = "
            f"{de['acf_lag_7']:.2f}). La estacionalidad anual esta presente "
            f"(ACF lag 365 = {de['acf_lag_365']:.2f}) pero no es modelada "
            "explicitamente por ninguno de los 12 modelos evaluados.",
            style="List Bullet",
        )

        if chart_acf_path and Path(chart_acf_path).exists():
            doc.add_picture(chart_acf_path, width=Inches(5.5))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ── Tabla Comparativa ──────────────────────────────────────
    doc.add_heading("1. Tabla Comparativa de Modelos", 1)
    doc.add_paragraph("Comparacion de 12 modelos: ML, estadisticos clasicos e hibridos.")

    ranking = validacion.get("ranking_unificado", [])
    if ranking:
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement

        def _set_cell_shading(cell, color_hex):
            """Aplica color de fondo a una celda de tabla."""
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), color_hex)
            shading.set(qn("w:val"), "clear")
            cell._tc.get_or_add_tcPr().append(shading)

        table = doc.add_table(rows=1, cols=10, style="Table Grid")
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        headers = ["Pos", "Modelo", "Escuela", "Familia", "MAE", "RMSE", "R2", "MAPE%", "MASE", "Score"]
        for c, h in enumerate(headers):
            cell = table.rows[0].cells[c]
            cell.text = h
            _set_cell_shading(cell, GREEN_HEX)
            for p_inner in cell.paragraphs:
                for run in p_inner.runs:
                    run.bold = True
                    run.font.size = Pt(7)
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for i, r in enumerate(ranking, 1):
            extra = r.get("metricas_extra", {})
            row = table.add_row()
            vals = [
                str(i), r["nombre"], r["escuela"][:3].upper(), r["familia"],
                str(r["mae"]), str(r["rmse"]), str(r["r2"]),
                str(r["mape_pct"]), str(extra.get("mase", "")),
                str(r["score_compuesto"]),
            ]
            for c, v in enumerate(vals):
                row.cells[c].text = v
                for p_inner in row.cells[c].paragraphs:
                    for run in p_inner.runs:
                        run.font.size = Pt(7)
                        if i == 1:
                            run.font.color.rgb = RGBColor(0x05, 0x96, 0x69)

    # ── Grafico de Scores ──────────────────────────────────────
    if chart_scores_path and Path(chart_scores_path).exists():
        doc.add_paragraph("")
        doc.add_picture(chart_scores_path, width=Inches(5.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ── Interpretacion ─────────────────────────────────────────
    doc.add_heading("2. Interpretacion", 1)
    doc.add_paragraph(_texto_interpretacion(ranking))

    ganador = validacion.get("ganador", {})
    doc.add_paragraph(
        f"Ganador: {ganador.get('nombre', '?')} "
        f"({ganador.get('escuela', '?')}, familia {ganador.get('familia', '?')}) "
        f"— Score compuesto: {ganador.get('score', '?')}"
    )

    # ── Cross-Validation ───────────────────────────────────────
    doc.add_heading("3. Cross-Validation (Walk-Forward, 5 folds)", 1)
    cv = validacion.get("cross_validation", {}).get("por_modelo", {})
    if cv:
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement

        def _set_cell_shading(cell, color_hex):
            shading = OxmlElement("w:shd")
            shading.set(qn("w:fill"), color_hex)
            shading.set(qn("w:val"), "clear")
            cell._tc.get_or_add_tcPr().append(shading)

        table2 = doc.add_table(rows=1, cols=8, style="Table Grid")
        for c, h in enumerate(["Modelo", "MAE mean", "MAE std", "RMSE mean",
                                "RMSE std", "R2 mean", "R2 std", "Folds"]):
            cell = table2.rows[0].cells[c]
            cell.text = h
            _set_cell_shading(cell, GREEN_HEX)
            for p_inner in cell.paragraphs:
                for run in p_inner.runs:
                    run.bold = True
                    run.font.size = Pt(7)
        for nombre, s in cv.items():
            row = table2.add_row()
            vals = [nombre, str(s.get("mae_mean", "")), str(s.get("mae_std", "")),
                    str(s.get("rmse_mean", "")), str(s.get("rmse_std", "")),
                    str(s.get("r2_mean", "")), str(s.get("r2_std", "")),
                    str(s.get("n_folds", ""))]
            for c, v in enumerate(vals):
                row.cells[c].text = v
                for p_inner in row.cells[c].paragraphs:
                    for run in p_inner.runs:
                        run.font.size = Pt(7)

    # ── Pruebas de Hipotesis ───────────────────────────────────
    doc.add_heading("4. Pruebas de Hipotesis", 1)
    tests = validacion.get("tests_estadisticos", {})
    for grupo in ["serie_original", "residuos_ganador", "diebold_mariano"]:
        for t in tests.get(grupo, []):
            doc.add_paragraph(
                f"{t.get('nombre', '?')}: p = {t.get('p_valor', '?')}, "
                f"conclusion: {t.get('conclusion', '?')}",
                style="List Bullet",
            )

    # ── Conclusion ─────────────────────────────────────────────
    doc.add_heading("5. Conclusion", 1)
    doc.add_paragraph(
        "Se evaluaron 12 modelos en total: 4 de machine learning clasico "
        "(Ridge, RandomForest, GradientBoosting, MLP), 6 estadisticos clasicos "
        "(Naive, Seasonal Naive, ARIMA, SARIMA, Holt-Winters, STL Forecast), "
        "y 2 hibridos (Residual ARIMA+GB, Stacking MLP+SARIMA). "
        "La validacion incluyo pruebas de estacionariedad (ADF, KPSS), "
        "normalidad de residuos (Shapiro-Wilk), autocorrelacion residual "
        "(Ljung-Box, Durbin-Watson), comparacion de Diebold-Mariano entre "
        "modelos, y walk-forward cross-validation con 5 folds. "
        "Los resultados completos, graficos y valores numericos exactos "
        "se encuentran en los archivos adjuntos (Excel y PDF)."
    )

    doc.save(str(p))
    return str(p)
