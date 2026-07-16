"""Modulo de chat de ayuda contextual."""
from .engine import answer

try:  # STT server-side es opcional (la app web usa el microfono del navegador).
    from .stt import transcribe
except ModuleNotFoundError:  # falta speech_recognition
    def transcribe(audio_bytes, lang="es"):  # type: ignore
        return None, "stt_no_disponible"
