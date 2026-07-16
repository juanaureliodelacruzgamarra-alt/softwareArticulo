"""Generacion de reporte PDF con ReportLab (A4 landscape)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak,
    Image, KeepTogether,
)

GREEN_HEX = "#059669"
GREEN_LIGHT = "#f0fdf4"


def generar_pdf(
    comparativa: dict,
    validacion: dict,
    chart_scores_path: str = "",
    chart_acf_path: str = "",
    datos_estacionariedad: dict | None = None,
    output_path: str | None = None,
) -> str:
    """Genera PDF con tablas, graficos, interpretacion y diagnostico
    de estacionariedad."""
    from . import REPORTS_DIR, _texto_interpretacion

    p = Path(output_path) if output_path else REPORTS_DIR / "resultados.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(p), pagesize=landscape(A4),
        leftMargin=10 * mm, rightMargin=10 * mm,
        topMargin=10 * mm, bottomMargin=10 * mm,
    )
    styles = getSampleStyleSheet()
    story = []

    # ── Portada ────────────────────────────────────────────────
    story.append(Paragraph(
        "Reporte de Modelos ML y Validacion Estadistica",
        styles["Title"],
    ))
    story.append(Paragraph(f"Fecha: {date.today().isoformat()}", styles["Normal"]))
    story.append(Spacer(1, 4 * mm))

    ds = validacion.get("dataset", {})
    story.append(Paragraph("Dataset", styles["Heading2"]))
    story.append(Paragraph(
        "Fuente: Kaggle — Store Item Demand Forecasting Challenge | "
        "Serie: Store 2, Item 28", styles["Normal"],
    ))
    story.append(Paragraph(
        f"Dias totales: {ds.get('n_total', '?')} | "
        f"Rango: {ds.get('fecha_inicio', '?')} → {ds.get('fecha_fin', '?')} | "
        f"Train: {ds.get('n_train', '?')} | Test: {ds.get('n_test', '?')}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 4 * mm))

    # ── Diagnostico Estacionariedad ────────────────────────────
    if datos_estacionariedad:
        story.append(Paragraph(
            "Diagnostico de Estacionariedad y Autocorrelacion",
            styles["Heading2"],
        ))
        de = datos_estacionariedad
        items = [
            f"ADF: estadistico = {de['adf_estadistico']}, "
            f"p-valor = {de['adf_p_valor']}. {de['adf_conclusion']}.",
            f"KPSS: estadistico = {de['kpss_estadistico']}, "
            f"p-valor = {de['kpss_p_valor']}. {de['kpss_conclusion']}.",
            f"ACF: lag_1 = {de['acf_lag_1']}, lag_7 = {de['acf_lag_7']}, "
            f"lag_14 = {de['acf_lag_14']}, lag_21 = {de['acf_lag_21']}, "
            f"lag_28 = {de['acf_lag_28']}, lag_365 = {de['acf_lag_365']}.",
        ]
        for item in items:
            story.append(Paragraph(f"• {item}", styles["Normal"]))
        story.append(Spacer(1, 3 * mm))

        if chart_acf_path and Path(chart_acf_path).exists():
            img = Image(chart_acf_path, width=400, height=160)
            story.append(img)
            story.append(Spacer(1, 3 * mm))

    # ── Tabla Comparativa ──────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("1. Tabla Comparativa de Modelos (12 modelos)", styles["Heading2"]))

    ranking = validacion.get("ranking_unificado", [])
    if ranking:
        data = [["#", "Modelo", "Escuela", "Familia", "MAE", "RMSE", "R2", "MAPE%", "Score"]]
        for i, r in enumerate(ranking, 1):
            data.append([
                str(i), r["nombre"], r["escuela"][:3].upper(), r["familia"],
                str(r["mae"]), str(r["rmse"]), str(r["r2"]),
                str(r["mape_pct"]), str(r["score_compuesto"]),
            ])

        t = Table(data, colWidths=[18, 120, 35, 55, 38, 38, 40, 38, 38])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(GREEN_HEX)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 6),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ALIGN", (1, 1), (1, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor(GREEN_LIGHT)]),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#ecfdf5")),
        ]))
        story.append(t)
        story.append(Spacer(1, 4 * mm))

    # ── Grafico Scores ─────────────────────────────────────────
    if chart_scores_path and Path(chart_scores_path).exists():
        img = Image(chart_scores_path, width=450, height=200)
        story.append(img)
        story.append(Spacer(1, 3 * mm))

    # ── Interpretacion ─────────────────────────────────────────
    story.append(Paragraph("2. Interpretacion", styles["Heading2"]))
    story.append(Paragraph(_texto_interpretacion(ranking), styles["Normal"]))
    story.append(Spacer(1, 3 * mm))

    ganador = validacion.get("ganador", {})
    story.append(Paragraph(
        f"Ganador: {ganador.get('nombre', '?')} "
        f"({ganador.get('escuela', '?')}, {ganador.get('familia', '?')}) "
        f"— Score: {ganador.get('score', '?')}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 4 * mm))

    # ── CV ─────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("3. Cross-Validation (Walk-Forward, 5 folds)", styles["Heading2"]))
    cv = validacion.get("cross_validation", {}).get("por_modelo", {})
    if cv:
        cv_data = [["Modelo", "MAE mean ± std", "RMSE mean ± std",
                     "R2 mean ± std", "Folds"]]
        for nombre, s in cv.items():
            cv_data.append([
                nombre[:30],
                f"{s.get('mae_mean', 0):.2f} ± {s.get('mae_std', 0):.2f}",
                f"{s.get('rmse_mean', 0):.2f} ± {s.get('rmse_std', 0):.2f}",
                f"{s.get('r2_mean', 0):.4f} ± {s.get('r2_std', 0):.4f}",
                str(s.get("n_folds", "")),
            ])
        t2 = Table(cv_data, colWidths=[100, 85, 85, 85, 40])
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(GREEN_HEX)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(t2)
    story.append(Spacer(1, 4 * mm))

    # ── Pruebas ────────────────────────────────────────────────
    story.append(Paragraph("4. Pruebas de Hipotesis", styles["Heading2"]))
    tests = validacion.get("tests_estadisticos", {})
    test_data = [["Prueba", "Estadistico", "p-valor", "Conclusion"]]
    for grupo in ["serie_original", "residuos_ganador", "diebold_mariano"]:
        for t in tests.get(grupo, []):
            test_data.append([
                t.get("nombre", "")[:40],
                str(t.get("estadistico", "")),
                str(t.get("p_valor", "")),
                t.get("conclusion", ""),
            ])

    if len(test_data) > 1:
        t3 = Table(test_data, colWidths=[200, 60, 60, 80])
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(GREEN_HEX)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(t3)

    # ── Conclusion ─────────────────────────────────────────────
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("5. Conclusion", styles["Heading2"]))
    story.append(Paragraph(
        "Se evaluaron 12 modelos: 4 de machine learning (Ridge, RandomForest, "
        "GradientBoosting, MLP), 6 estadisticos (Naive, Seasonal Naive, ARIMA, "
        "SARIMA, Holt-Winters, STL Forecast), y 2 hibridos (Residual ARIMA+GB, "
        "Stacking MLP+SARIMA). La validacion incluyo pruebas ADF, KPSS, "
        "Ljung-Box, Shapiro-Wilk, Durbin-Watson, Diebold-Mariano y walk-forward "
        "CV con 5 folds.",
        styles["Normal"],
    ))

    doc.build(story)
    return str(p)
