"""Tests del modulo de chat: FAQ matching, engine fallback, STT error handling."""

from __future__ import annotations

import io

import pytest

from src.chat.faq import find_best
from src.chat.engine import answer
from src.chat.ai_provider import disponible as ai_disponible


def test_faq_find_best_exact_match():
    result = find_best("¿Qué es MAE?")
    assert result is not None
    assert "Mean Absolute Error" in result or "Error Absoluto Medio" in result


def test_faq_find_best_partial_match():
    result = find_best("explicame que significa MAPE")
    assert result is not None
    assert "MAPE" in result or "porcentaje" in result.lower()


def test_faq_find_best_english():
    result = find_best("What is R2 score?")
    assert result is not None
    assert "R²" in result or "determinacion" in result.lower()


def test_faq_find_best_unrelated():
    result = find_best("capital de francia paris torre eiffel")
    # Con TF-IDF, frases muy diferentes pueden tener score bajo o None
    # Lo importante es que no devuelva un match obvio de metrica
    if result is not None:
        # Si hubo match, verificar que NO sea sobre metricas del dashboard
        assert "MAE" not in result
        assert "RMSE" not in result


def test_faq_find_best_empty():
    result = find_best("")
    assert result is None


def test_engine_faq_hit():
    resp = answer("¿Qué es R²?", lang="es")
    assert len(resp) > 20
    assert "R²" in resp or "coeficiente" in resp


def test_engine_fallback_no_match():
    """Sin Gemini, una pregunta sin match en FAQ debe devolver fallback."""
    resp = answer("¿Cuál es la capital de Perú?", lang="es")
    assert len(resp) > 10


def test_engine_empty_question():
    resp = answer("", lang="es")
    assert len(resp) > 5


def test_ai_provider_not_configured():
    """Sin GEMINI_API_KEY, la IA no debe estar disponible."""
    import os
    key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        assert not ai_disponible()
    finally:
        if key:
            os.environ["GEMINI_API_KEY"] = key


def test_stt_error_messages():
    """Verifica que las claves i18n de errores STT existen en ambos idiomas."""
    from src.i18n import t, set_lang
    import streamlit as st

    for lang in ["es", "en"]:
        st.session_state.lang = lang
        for key in [
            "chat.stt_not_understood", "chat.stt_no_internet",
            "chat.stt_error", "chat.ai_not_configured",
            "chat.ai_error", "chat.fallback",
        ]:
            text = t(key, lang=lang)
            assert text, f"Missing translation for {key} in {lang}"
            assert text != key, f"Untranslated key: {key} in {lang}"


def test_faq_has_required_topics():
    """La FAQ debe cubrir los temas clave."""
    from src.chat.faq import FAQ
    all_q = " ".join(q for q, _ in FAQ).lower()
    all_a = " ".join(a for _, a in FAQ).lower()
    all_text = all_q + " " + all_a
    required = ["mae", "rmse", "mape", "smape", "mase", "adf", "kpss",
                "ljung", "shapiro", "durbin", "diebold", "cross-validation",
                "score compuesto", "hibrido", "features", "theil"]
    found_r2 = "r²" in all_text or "r2" in all_text
    assert found_r2, "FAQ debe cubrir R²"
    for term in required:
        assert term in all_text, f"FAQ debe cubrir el tema: {term}"
