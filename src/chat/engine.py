"""Orquestador del chat: FAQ -> Gemini -> fallback."""

from __future__ import annotations

import logging
from typing import Optional

from src.i18n import t

from .faq import find_best
from .context import build_context
from .ai_provider import disponible as ai_disponible, ask as ai_ask

log = logging.getLogger(__name__)


def answer(question: str, comparativa: dict | None = None,
           validacion: dict | None = None,
           lang: str = "es") -> str:
    """Responde una pregunta usando FAQ primero, luego Gemini, luego fallback.

    Args:
        question: Pregunta del usuario en texto.
        comparativa: Datos de la comparativa (dict del orquestador).
        validacion: Datos de la validacion (dict del orquestador).
        lang: Idioma activo ('es' o 'en').

    Returns:
        Texto de respuesta.
    """
    question = question.strip()
    if not question:
        return t("chat.empty_question", lang=lang)

    # 1. FAQ
    faq_answer = find_best(question)
    if faq_answer is not None:
        ctx = build_context(comparativa, validacion)
        if ctx:
            faq_answer += f"\n\n({ctx})"
        return faq_answer

    # 2. Gemini (si esta configurado)
    if ai_disponible():
        ctx = build_context(comparativa, validacion)
        return ai_ask(question, context=ctx, lang=lang)

    # 3. Fallback
    return t("chat.fallback", lang=lang)
