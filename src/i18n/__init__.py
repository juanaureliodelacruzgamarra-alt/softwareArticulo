"""Sistema de internacionalizacion (i18n) con gettext.

Uso:
    from src.i18n import t, set_lang, get_lang

    t("home.title")                # "Resumen Ejecutivo" o "Executive Summary"
    t("home.mae_note", mae=10.5)   # interpolacion con placeholders
    set_lang("en")
    get_lang()                     # "es" o "en"
"""

from __future__ import annotations

import gettext
import logging
from pathlib import Path

try:  # streamlit es opcional: solo se usa para el estado de sesion del dashboard Streamlit.
    import streamlit as st           # type: ignore
except ModuleNotFoundError:          # la app web FastAPI pasa `lang` explicito y no lo necesita.
    st = None

log = logging.getLogger(__name__)

_LOCALES_DIR = Path(__file__).resolve().parent / "locales"

DOMAIN = "messages"
FALLBACK_LANG = "es"
SUPPORTED = {"es", "en"}


def _current_lang() -> str:
    """Obtiene el idioma activo desde st.session_state, con fallback a 'es'."""
    if st is None:
        return FALLBACK_LANG
    lang = st.session_state.get("lang", FALLBACK_LANG)
    if lang not in SUPPORTED:
        lang = FALLBACK_LANG
    return lang


def set_lang(lang: str) -> None:
    """Cambia el idioma activo. Persiste en st.session_state."""
    if st is not None and lang in SUPPORTED:
        st.session_state.lang = lang


def get_lang() -> str:
    """Devuelve el idioma activo."""
    return _current_lang()


def t(key: str, lang: str | None = None, **kwargs) -> str:
    """Traduce una clave al idioma activo.

    Args:
        key: Clave de traduccion (ej. "home.title").
        lang: Idioma forzado (None = usar el activo).
        **kwargs: Placeholders para interpolacion (ej. t("text", name="X")).

    Returns:
        Texto traducido, o la clave misma si no se encuentra.
    """
    lang = lang or _current_lang()
    try:
        translation = gettext.translation(
            DOMAIN, localedir=str(_LOCALES_DIR), languages=[lang], fallback=True,
        )
        text = translation.gettext(key)
    except Exception:
        text = key

    if text == key:
        # Intentar fallback a es
        if lang != FALLBACK_LANG:
            return t(key, lang=FALLBACK_LANG, **kwargs)

    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError) as e:
            log.warning("i18n interpolation failed for key=%r: %s", key, e)

    return text
