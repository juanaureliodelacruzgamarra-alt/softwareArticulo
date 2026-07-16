"""Integration test: pipeline -> reports end-to-end."""
from __future__ import annotations

import os
import tempfile
from datetime import date

import numpy as np
import pytest


def test_pipeline_to_reports_e2e(tmp_path):
    """Full flow: CSV -> train 12 models -> ranking -> generate 3 reports."""
    import sys
    sys.path.insert(0, '.')
    np.random.seed(42)

    # 1. Build dataset
    from src.pipeline.dataset import construir_dataset
    split = construir_dataset("data/dataset_publico.csv")
    assert split.n_train > 100
    assert split.n_test >= 3

    # 2. Comparativa (4 ML models)
    from src.pipeline.orquestador import generar_comparativa
    comp = generar_comparativa(split)
    assert len(comp["ranking"]) == 4
    assert len(comp["forecast_7_dias"]) == 7

    # 3. Validacion completa (12 models)
    from src.pipeline.validacion import generar_validacion
    val = generar_validacion(split)
    ranking = val["ranking_unificado"]
    assert len(ranking) >= 10
    assert val["ganador"]["nombre"]

    # 4. Generate charts
    from src.reports import (
        generar_acf_chart, generar_scores_chart, generar_datos_estacionariedad,
    )
    chart_acf = generar_acf_chart("data/dataset_publico.csv",
                                   output_path=str(tmp_path / "acf.png"))
    chart_scores = generar_scores_chart(ranking,
                                         output_path=str(tmp_path / "scores.png"))
    de = generar_datos_estacionariedad("data/dataset_publico.csv")
    assert de["acf_lag_7"] > 0.5

    # 5. Generate reports
    from src.reports.excel import generar_excel
    from src.reports.word import generar_docx
    from src.reports.pdf import generar_pdf

    xlsx = generar_excel(comp, val, de, output_path=str(tmp_path / "out.xlsx"))
    assert os.path.getsize(xlsx) > 5000

    docx = generar_docx(comp, val, chart_scores, chart_acf, de,
                         output_path=str(tmp_path / "out.docx"))
    assert os.path.getsize(docx) > 50000

    pdf = generar_pdf(comp, val, chart_scores, chart_acf, de,
                       output_path=str(tmp_path / "out.pdf"))
    assert os.path.getsize(pdf) > 50000

    # 6. Verify reports aren't corrupt
    import openpyxl
    wb = openpyxl.load_workbook(xlsx)
    assert len(wb.sheetnames) >= 4
    wb.close()

    import docx as docx_lib
    doc = docx_lib.Document(docx)
    assert len(doc.paragraphs) > 10
    assert len(doc.tables) >= 1
