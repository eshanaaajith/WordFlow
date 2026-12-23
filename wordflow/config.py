"""Settings, all overridable through environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "ml": "Malayalam",
    "kn": "Kannada",
}

# USD per 1M tokens (input, output), standard paid tier, checked 2026-12-23:
# https://ai.google.dev/gemini-api/docs/pricing
# Models missing from this table are reported with an unknown cost, never zero.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
}


class ConfigError(RuntimeError):
    """The environment is missing something WordFlow needs."""


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ConfigError(
            "GEMINI_API_KEY is not set. Create a key at https://aistudio.google.com/apikey "
            "and export it as an environment variable (see README)."
        )
    return key


def model_name() -> str:
    return os.environ.get("WORDFLOW_MODEL") or DEFAULT_MODEL


def embedding_model_name() -> str:
    return os.environ.get("WORDFLOW_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL


def trace_path() -> Path | None:
    """Where traces are written, or None when WORDFLOW_TRACE=0."""
    if os.environ.get("WORDFLOW_TRACE") == "0":
        return None
    return Path(os.environ.get("WORDFLOW_TRACE_FILE") or ROOT / "traces" / "traces.jsonl")


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
