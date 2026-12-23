"""Small span tracer. Every LLM, embedding and tool call becomes one JSONL line."""

import json
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PREVIEW_CHARS = 500


@dataclass
class Span:
    name: str
    kind: str  # "task", "llm", "embedding" or "tool"
    trace_id: str
    span_id: str
    parent_id: str | None
    started_at: float
    latency_ms: float = 0.0
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


_current: ContextVar[Span | None] = ContextVar("wordflow_span", default=None)


def preview(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


class Tracer:
    """Keeps finished spans in memory and, if a path is given, appends them to it."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.spans: list[Span] = []
        self._lock = threading.Lock()

    @contextmanager
    def span(self, name: str, kind: str, **attributes: Any) -> Iterator[Span]:
        parent = _current.get()
        span = Span(
            name=name,
            kind=kind,
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent.span_id if parent else None,
            started_at=time.time(),
            attributes=attributes,
        )
        token = _current.set(span)
        start = time.perf_counter()
        try:
            yield span
        except Exception as exc:
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            _current.reset(token)
            self._record(span)

    def _record(self, span: Span) -> None:
        with self._lock:
            self.spans.append(span)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(span), ensure_ascii=False, default=str) + "\n")

    def for_trace(self, trace_id: str) -> list[Span]:
        with self._lock:
            return [s for s in self.spans if s.trace_id == trace_id]


def load_last_trace(path: Path) -> list[Span]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        spans = [Span(**json.loads(line)) for line in f if line.strip()]
    return [s for s in spans if s.trace_id == spans[-1].trace_id] if spans else []


def render_tree(spans: list[Span]) -> str:
    """Draw one trace as an indented tree."""
    children: dict[str | None, list[Span]] = {}
    for span in sorted(spans, key=lambda s: s.started_at):
        children.setdefault(span.parent_id, []).append(span)
    lines: list[str] = []

    def walk(parent_id: str | None, depth: int) -> None:
        for span in children.get(parent_id, []):
            parts = [f"{'  ' * depth}[{span.kind}] {span.name}", f"{span.latency_ms:.0f} ms"]
            if "input_tokens" in span.attributes:
                parts.append(
                    f"{span.attributes['input_tokens']} in / {span.attributes['output_tokens']} out"
                )
            if span.attributes.get("cost_usd") is not None:
                parts.append(f"${span.attributes['cost_usd']:.6f}")
            if span.error:
                parts.append(f"ERROR {span.error}")
            lines.append("  ".join(parts))
            walk(span.span_id, depth + 1)

    walk(None, 0)
    return "\n".join(lines)
