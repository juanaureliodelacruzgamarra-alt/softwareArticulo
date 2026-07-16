"""Proveedor IA: Gemini Flash como fallback para preguntas fuera de la FAQ.

Si no hay GEMINI_API_KEY configurada, responde amablemente que no esta disponible.
Incluye rate limiting simple.
"""

from __future__ import annotations

import logging
import time
import os

from src.i18n import t

log = logging.getLogger(__name__)

_MAX_REQUESTS_PER_MINUTE = 10
_request_times: list[float] = []


def _rate_limit_ok() -> bool:
    now = time.time()
    global _request_times
    _request_times = [t for t in _request_times if now - t < 60]
    return len(_request_times) < _MAX_REQUESTS_PER_MINUTE


def disponible() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def ask(question: str, context: str = "", lang: str = "es") -> str:
    """Pregunta a Gemini Flash. Devuelve la respuesta o un mensaje de error."""
    if not disponible():
        return t("chat.ai_not_configured", lang=lang)

    if not _rate_limit_ok():
        return t("chat.ai_rate_limited", lang=lang)

    try:
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

        prompt = (
            "Eres un asistente especializado en forecasting, machine learning "
            "y validacion estadistica. Ayudas a usuarios de un dashboard que "
            "compara 12 modelos de pronostico sobre un dataset publico de retail. "
            "Responde de forma concisa (max 4 oraciones) y precisa.\n\n"
        )
        if lang == "en":
            prompt += "Responde en ingles.\n\n"
        else:
            prompt += "Responde en espanol.\n\n"

        if context:
            prompt += f"Contexto actual del dashboard:\n{context}\n\n"

        prompt += f"Pregunta del usuario: {question}"

        response = client.models.generate_content(
            model="gemini-2.0-flash", contents=prompt,
        )
        _request_times.append(time.time())
        return response.text.strip()

    except Exception as e:
        log.warning("Gemini fallo: %s", e)
        return t("chat.ai_error", lang=lang)
