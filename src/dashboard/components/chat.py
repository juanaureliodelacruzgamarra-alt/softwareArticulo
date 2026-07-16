"""Chat de ayuda contextual: texto + voz, integrado como panel persistente."""

from __future__ import annotations

import logging
import time

import streamlit as st
from src.i18n import t, get_lang
from src.chat.engine import answer
from src.chat.stt import transcribe

log = logging.getLogger(__name__)


def render_chat(comparativa: dict | None = None, validacion: dict | None = None):
    """Renderiza el componente de chat flotante (sidebar inferior o expander)."""

    lang = get_lang()

    # ── Init chat history ────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.sidebar.markdown("---")
    st.sidebar.subheader(t("chat.title", lang=lang))

    # ── Sugerencias rapidas ──────────────────────────────
    suggestions = [
        t("chat.suggest_metrics", lang=lang),
        t("chat.suggest_winner", lang=lang),
        t("chat.suggest_cv", lang=lang),
        t("chat.suggest_models", lang=lang),
    ]
    for s in suggestions:
        if st.sidebar.button(s, key=f"sug_{hash(s)}", use_container_width=True):
            _add_message("user", s)
            _process_and_respond(s, comparativa, validacion, lang)

    # ── Audio input ──────────────────────────────────────
    audio_value = st.sidebar.audio_input(t("chat.mic_placeholder", lang=lang))

    if audio_value is not None:
        with st.sidebar.status(t("chat.listening", lang=lang), expanded=True):
            text, error = transcribe(audio_value.getvalue(), lang=lang)
        if text:
            _add_message("user", f"🎤 {text}")
            _process_and_respond(text, comparativa, validacion, lang)
        elif error:
            err_map = {
                "no_entendido": t("chat.stt_not_understood", lang=lang),
                "sin_conexion": t("chat.stt_no_internet", lang=lang),
                "error_stt": t("chat.stt_error", lang=lang),
            }
            st.sidebar.warning(err_map.get(error, error))

    # ── Text input ───────────────────────────────────────
    if prompt := st.sidebar.chat_input(t("chat.placeholder", lang=lang)):
        _add_message("user", prompt)
        _process_and_respond(prompt, comparativa, validacion, lang)

    # ── Chat history ─────────────────────────────────────
    with st.sidebar.container(height=300):
        for msg in st.session_state.chat_history[-20:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # ── Clear button ─────────────────────────────────────
    if st.session_state.chat_history and st.sidebar.button(
        t("chat.clear", lang=lang), use_container_width=True
    ):
        st.session_state.chat_history = []


def _add_message(role: str, content: str):
    st.session_state.chat_history.append({"role": role, "content": content})


def _process_and_respond(prompt: str, comparativa, validacion, lang: str):
    with st.sidebar.status(t("chat.thinking", lang=lang), expanded=False):
        resp = answer(prompt, comparativa=comparativa,
                      validacion=validacion, lang=lang)
    _add_message("assistant", resp)
