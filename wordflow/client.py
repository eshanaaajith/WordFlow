"""Thin wrapper over the google-genai SDK that traces every call."""

from typing import Any, TypeVar

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from . import config
from .tracing import Tracer, preview

T = TypeVar("T", bound=BaseModel)

TIMEOUT_MS = 60_000
EMBED_BATCH = 50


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
                retry_options=types.HttpRetryOptions(
                    attempts=4, http_status_codes=[429, 500, 502, 503, 504]
                ),
            ),
        )

    def raw(
        self, contents: Any, cfg: types.GenerateContentConfig, name: str = "generate"
    ) -> types.GenerateContentResponse:
        """One traced generate_content call."""
        with self.tracer.span(name, "llm", model=self.model, input=preview(contents)) as span:
            response = self.client.models.generate_content(
                model=self.model, contents=contents, config=cfg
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
        """Return one L2-normalised row per text."""
        rows: list[list[float]] = []
        with self.tracer.span("embed", "embedding", model=self.embedding_model, count=len(texts)):
            for i in range(0, len(texts), EMBED_BATCH):
                batch = texts[i : i + EMBED_BATCH]
                # Each text needs its own Content: gemini-embedding-2 merges a plain
                # list of strings into a single vector.
                response = self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
                )
                embeddings = response.embeddings or []
                if len(embeddings) != len(batch):
                    raise LLMError(f"Expected {len(batch)} embeddings, got {len(embeddings)}.")
                rows.extend(e.values or [] for e in embeddings)
        matrix = np.array(rows, dtype=float)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _why_empty(response: types.GenerateContentResponse) -> str:
    if response.prompt_feedback and response.prompt_feedback.block_reason:
        return f"prompt blocked: {response.prompt_feedback.block_reason}"
    if response.candidates:
        return f"finish reason: {response.candidates[0].finish_reason}"
    return "no candidates"
