"""HTML page routes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

templates_dir = Path(__file__).resolve().parent.parent / "templates"
_jinja_env = Environment(
    loader=FileSystemLoader(str(templates_dir)),
    autoescape=select_autoescape(["html"]),
)

router = APIRouter()

def _render(request: Request, template_name: str, page_id: str) -> HTMLResponse:
    lang = request.cookies.get("lang", "es")
    template = _jinja_env.get_template(template_name)
    content = template.render(request=request, page_id=page_id, lang=lang)
    return HTMLResponse(content)

@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    return _render(request, "pages/home.html", "home")

@router.get("/comparativa", response_class=HTMLResponse)
def comparativa(request: Request):
    return _render(request, "pages/comparativa.html", "comparativa")

@router.get("/forecast", response_class=HTMLResponse)
def forecast_page(request: Request):
    return _render(request, "pages/forecast.html", "forecast")

@router.get("/validacion", response_class=HTMLResponse)
def validacion(request: Request):
    return _render(request, "pages/validacion.html", "validacion")

@router.get("/eda", response_class=HTMLResponse)
def eda_page(request: Request):
    return _render(request, "pages/eda.html", "eda")

@router.get("/reportes", response_class=HTMLResponse)
def reportes(request: Request):
    return _render(request, "pages/reportes.html", "reportes")

@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    return _render(request, "pages/settings.html", "settings")
