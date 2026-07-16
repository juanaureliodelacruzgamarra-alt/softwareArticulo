"""FastAPI application entry point."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from src.web.routers import api, web

app = FastAPI(title="Forecast Benchmark", version="1.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

app.include_router(web.router)
app.include_router(api.router)


@app.on_event("startup")
def _prewarm_pipeline():
    """Precalienta el cache del pipeline en un hilo aparte para que la
    primera carga de la pagina no espere ~15s de entrenamiento."""
    import threading
    threading.Thread(target=api.warm_cache, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok", "app": "Forecast Benchmark", "version": "1.0",
            "pipeline_ready": api.pipeline_ready()}
