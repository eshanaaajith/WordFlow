"""Thin wrapper over the google-genai SDK that traces every call."""

import re
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from . import config
from .tracing import Span, Tracer, preview

T = TypeVar("T", bound=BaseModel)

TIMEOUT_MS = 60_000
EMBED_BATCH = 50
MAX_RATE_LIMIT_RETRIES = 6
DEFAULT_RETRY_SECONDS = 20.0


class LLMError(RuntimeError):
    """Gemini answered, but not with something we can use."""


class LLM:
    def __init__(
        self,
        model: str | None = None,
        tracer: Tracer | None = None,
        client: genai.Client | None = None,
    ):
        self.model = model or config.model_name()
        self.embedding_model = config.embedding_model_name()
        self.tracer = tracer or Tracer(config.trace_path())
        self.client = client or genai.Client(
            api_key=config.api_key(),
            http_options=types.HttpOptions(
                timeout=TIMEOUT_MS,
                # 429 is handled in _call, which waits as long as Gemini asks.
                retry_options=types.HttpRetryOptions(
                    attempts=4, http_status_codes=[500, 502, 503, 504]
                ),
            ),
        )
        self._resume_at: dict[str, float] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._embed_lock = threading.Lock()

    def _call(self, span: Span, model: str, request: Callable[[], Any]) -> Any:
        """Send a request, waiting out per-minute rate limits.

        The pause is shared by all threads using the model. Time spent waiting is recorded
        on the span so that it can be separated from model latency.
        """
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            wait = self._resume_at.get(model, 0.0) - time.monotonic()
            if wait > 0:
                start = time.perf_counter()
                time.sleep(wait)
                add_wait(span, start)
            try:
                return request()
            except errors.APIError as exc:
                delay = retry_delay(exc)
                if delay is None or attempt == MAX_RATE_LIMIT_RETRIES:
                    raise
                print(f"Rate limited on {model}; waiting {delay:.0f}s...", file=sys.stderr)
                resume = time.monotonic() + delay
                self._resume_at[model] = max(self._resume_at.get(model, 0.0), resume)

    def raw(
        self, contents: Any, cfg: types.GenerateContentConfig, name: str = "generate"
    ) -> types.GenerateContentResponse:
        """One traced generate_content call."""
        with self.tracer.span(name, "llm", model=self.model, input=preview(contents)) as span:
            response = self._call(
                span,
                self.model,
                lambda: self.client.models.generate_content(
                    model=self.model, contents=contents, config=cfg
                ),
            )
            usage = response.usage_metadata
            if usage:
                tokens_in = (usage.prompt_token_count or 0) + (
                    usage.tool_use_prompt_token_count or 0
                )
                # Thinking tokens are billed as output.
                tokens_out = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
                span.attributes.update(
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    cost_usd=config.cost_usd(self.model, tokens_in, tokens_out),
                )
            calls = response.function_calls
            span.attributes["output"] = preview(
                [{"call": c.name, "args": c.args} for c in calls] if calls else response.text or ""
            )
            return response

    def generate(
        self, system: str, prompt: str, *, temperature: float = 0.7, name: str = "generate"
    ) -> str:
        response = self.raw(
            prompt,
            types.GenerateContentConfig(system_instruction=system, temperature=temperature),
            name,
        )
        if not response.text:
            raise LLMError(f"Gemini returned no text ({_why_empty(response)}).")
        return response.text.strip()

    def generate_json(self, system: str, prompt: str, schema: type[T], *, name: str) -> T:
        """Structured output: the reply is validated against a Pydantic model."""
        response = self.raw(
            prompt,
            types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=schema,
            ),
            name,
        )
        if not response.text:
            raise LLMError(f"Gemini returned no text ({_why_empty(response)}).")
        try:
            return schema.model_validate_json(response.text)
        except ValueError as exc:
            raise LLMError(f"Gemini returned invalid {schema.__name__} JSON: {exc}") from exc

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised row per text. Vectors are cached for this LLM's lifetime."""
        with self.tracer.span(
            "embed", "embedding", model=self.embedding_model, count=len(texts)
        ) as span:
            start = time.perf_counter()
            with self._embed_lock:  # so that threads never embed the same text twice
                add_wait(span, start)
                missing = [t for t in dict.fromkeys(texts) if t not in self._vectors]
                span.attributes["cached"] = len(texts) - len(missing)
                for i in range(0, len(missing), EMBED_BATCH):
                    self._embed_batch(span, missing[i : i + EMBED_BATCH])
                return np.array([self._vectors[t] for t in texts])

    def _embed_batch(self, span: Span, batch: list[str]) -> None:
        # Each text needs its own Content: gemini-embedding-2 merges a plain list of
        # strings into a single vector.
        contents = [types.Content(parts=[types.Part(text=t)]) for t in batch]
        response = self._call(
            span,
            self.embedding_model,
            lambda: self.client.models.embed_content(model=self.embedding_model, contents=contents),
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise LLMError(f"Expected {len(batch)} embeddings, got {len(embeddings)}.")
        for text, embedding in zip(batch, embeddings, strict=True):
            vector = np.array(embedding.values, dtype=float)
            self._vectors[text] = vector / np.linalg.norm(vector)


def add_wait(span: Span, start: float) -> None:
    waited = (time.perf_counter() - start) * 1000
    span.attributes["wait_ms"] = round(span.attributes.get("wait_ms", 0.0) + waited, 2)


def retry_delay(exc: errors.APIError) -> float | None:
    """Seconds to wait before retrying, or None if waiting will not help."""
    if exc.code != 429:
        return None
    text = str(exc.details)
    if "PerDay" in text:  # a daily quota will not recover within a run
        return None
    match = re.search(r"'retryDelay': '([\d.]+)s'", text)
    return (float(match.group(1)) if match else DEFAULT_RETRY_SECONDS) + 1


def _why_empty(response: types.GenerateContentResponse) -> str:
    if response.prompt_feedback and response.prompt_feedback.block_reason:
        return f"prompt blocked: {response.prompt_feedback.block_reason}"
    if response.candidates:
        return f"finish reason: {response.candidates[0].finish_reason}"
    return "no candidates"
