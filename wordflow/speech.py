"""Optional text-to-speech (pip install -r requirements-optional.txt)."""

import tempfile
from pathlib import Path

MAX_CHARS = 300


def available() -> bool:
    try:
        import gtts  # noqa: F401
        import playsound  # noqa: F401
    except ImportError:
        return False
    return True


def speak(text: str, lang: str) -> None:
    from gtts import gTTS
    from playsound import playsound

    clean = " ".join(text.replace("*", "").split())[:MAX_CHARS]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        audio = Path(folder) / "speech.mp3"
        gTTS(text=clean, lang=lang).save(str(audio))
        playsound(str(audio))
