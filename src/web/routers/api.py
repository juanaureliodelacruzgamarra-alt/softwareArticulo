"""API JSON endpoints for pipeline data, chat, and reports."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import APIRouter, Query, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api")

# ── Cached pipeline data ──────────────────────────────────
_cache_comparativa = None
_cache_validacion = None
_cache_time = 0
CACHE_TTL = 3600

def _get_pipeline_data():
    import time
    global _cache_comparativa, _cache_validacion, _cache_time
    now = time.time()
    if _cache_comparativa and (now - _cache_time) < CACHE_TTL:
        return _cache_comparativa, _cache_validacion
    from src.pipeline.dataset import construir_dataset
    from src.pipeline.orquestador import generar_comparativa
    from src.pipeline.validacion import generar_validacion
    split = construir_dataset("data/dataset_publico.csv")
    _cache_comparativa = generar_comparativa(split)
    _cache_validacion = generar_validacion(split)
    _cache_time = now
    return _cache_comparativa, _cache_validacion


@router.get("/pipeline")
def pipeline_data():
    comp, val = _get_pipeline_data()
    return {"comparativa": comp, "validacion": val}


@router.get("/forecast/{dias}")
def forecast_endpoint(dias: int = 7):
    if dias < 1 or dias > 60:
        raise HTTPException(400, "dias must be 1-60")
    from src.pipeline.dataset import construir_dataset, _leer_csv, _rellenar_dias
    from src.pipeline.modelos import entrenar_todos, rankear
    from src.pipeline.orquestador import _forecast_multi_step

    split = construir_dataset("data/dataset_publico.csv")
    resultados = entrenar_todos(split.X_train, split.y_train, split.X_test, split.y_test)
    modelo = rankear(resultados)[0].modelo_entrenado
    df_raw = _leer_csv("data/dataset_publico.csv")
    df_serie = _rellenar_dias(df_raw)[["fecha", "kg"]]
    historico = df_serie.tail(60).copy()
    historico["fecha"] = historico["fecha"].astype(str)
    forecast = _forecast_multi_step(modelo, df_serie, dias=dias)
    return {
        "historico": [{"fecha": r["fecha"], "kg": r["kg"]} for _, r in historico.iterrows()],
        "forecast": forecast,
    }


@router.get("/chat")
def chat_endpoint(q: str = Query(...), lang: str = Query("es")):
    from src.chat.engine import answer
    comp, val = _get_pipeline_data()
    resp = answer(q, comparativa=comp, validacion=val, lang=lang)
    return {"response": resp, "lang": lang}


@router.get("/chat/transcribe")
def chat_transcribe_endpoint():
    """Placeholder: browser-side STT handles transcription.
    This endpoint exists for server-side fallback if needed."""
    return {"text": "", "error": "Usa el microfono del navegador"}


@router.get("/reports/download/{filename}")
def download_report(filename: str):
    path = Path("reports_output") / filename
    if not path.exists():
        raise HTTPException(404, f"Report {filename} not found")
    content_types = {
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pdf": "application/pdf",
    }
    ext = Path(filename).suffix
    return FileResponse(path, media_type=content_types.get(ext, "application/octet-stream"),
                        filename=filename)


@router.get("/i18n/{lang}")
def i18n_keys(lang: str = "es"):
    """Devuelve las claves i18n para el frontend."""
    import gettext
    try:
        t = gettext.translation("messages", localedir="src/i18n/locales",
                                languages=[lang], fallback=True)
        # Return ALL keys as a dict (the frontend needs some labels)
        import re
        keys = {}
        with open(f"src/i18n/locales/{lang}/LC_MESSAGES/messages.po") as f:
            content = f.read()
        for m in re.finditer(r'msgid "(.+?)"\nmsgstr "(.+?)"', content, re.DOTALL):
            keys[m.group(1)] = m.group(2)
        return {"lang": lang, "keys": keys}
    except Exception:
        return {"lang": lang, "keys": {}}
