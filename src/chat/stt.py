"""Speech-to-text via Google Web Speech API (online)."""

from __future__ import annotations

import io
import logging

import speech_recognition as sr  # requiere el paquete 'speech_recognition' (opcional)

log = logging.getLogger(__name__)


def transcribe(audio_bytes: bytes, lang: str = "es") -> tuple[str | None, str | None]:
    """Transcribe audio usando Google Web Speech API (gratis, requiere internet).

    Args:
        audio_bytes: Audio en formato compatible (WAV, etc.).
        lang: Codigo de idioma ('es' -> 'es-ES', 'en' -> 'en-US').

    Returns:
        (texto_transcrito, error_message). Si error, texto_transcrito es None.
    """
    lang_map = {"es": "es-ES", "en": "en-US"}
    speech_lang = lang_map.get(lang, "es-ES")

    recognizer = sr.Recognizer()

    try:
        import wave
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        with sr.AudioFile(tmp_path) as source:
            audio = recognizer.record(source)

        import os
        os.unlink(tmp_path)

        text = recognizer.recognize_google(audio, language=speech_lang)
        return text, None

    except sr.UnknownValueError:
        return None, "no_entendido"
    except sr.RequestError as e:
        log.warning("Google Speech API error: %s", e)
        return None, "sin_conexion"
    except Exception as e:
        log.warning("STT error: %s", e)
        return None, "error_stt"
