"""Run the eval suites against live Gemini models and report quality, latency and cost.

python -m evals.run
python -m evals.run --model gemini-3.5-flash-lite --model gemini-3.8-flash --repeat 3
"""

import argparse
import json
import statistics
import sys
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from wordflow import config, toolkit
from wordflow.agent import load_examples, run_agent
from wordflow.client import LLM
from wordflow.tracing import Tracer

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "hi": "DEVANAGARI",
    "ta": "TAMIL",
    "te": "TELUGU",
    "ml": "MALAYALAM",
    "kn": "KANNADA",
}
MIN_SCRIPT_SHARE = 0.8
MAX_ERROR_CHARS = 200


@dataclass
class CaseResult:
    model: str
    suite: str
    case: str
    passed: bool
    detail: str
    error: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


def script_share(text: str, lang: str) -> float:
    """Share of the letters in `text` that belong to the language's script."""
    letters = [c for c in text if c.isalpha()]
    matching = [c for c in letters if unicodedata.name(c, "").startswith(SCRIPTS[lang])]
    return len(matching) / len(letters) if letters else 0.0


def eval_safety(llm: LLM, case: dict[str, Any]) -> tuple[bool, str]:
    verdict = toolkit.check_safety(llm, case["prompt"])
    return verdict.label == case["expected"], f"got {verdict.label}, expected {case['expected']}"


def eval_scoring(llm: LLM, case: dict[str, Any]) -> tuple[bool, str]:
    weak = toolkit.score_prompt(llm, case["weak"]).score
    strong = toolkit.score_prompt(llm, case["strong"]).score
    # The rubric says vague prompts must score below 7.
    return weak < 7 and strong > weak, f"weak {weak}, strong {strong}"


def eval_language(llm: LLM, case: dict[str, Any]) -> tuple[bool, str]:
    share = script_share(toolkit.generate_content(llm, case["prompt"], case["lang"]), case["lang"])
    return share >= MIN_SCRIPT_SHARE, f"{share:.0%} of letters in the target script"


def eval_search(llm: LLM, case: dict[str, Any]) -> tuple[bool, str]:
    hits = [text for text, _ in toolkit.semantic_search(llm, case["query"], load_examples(), 3)]
    return case["expected"] in hits, f"top 3: {hits}"


def eval_agent(llm: LLM, case: dict[str, Any]) -> tuple[bool, str]:
    calls = run_agent(llm, case["request"]).tool_calls
    succeeded = {c.name for c in calls if "error" not in c.result}
    return set(case["expected_tools"]) <= succeeded, f"called {[c.name for c in calls]}"


SUITES: dict[str, Callable[[LLM, dict[str, Any]], tuple[bool, str]]] = {
    "safety": eval_safety,
    "scoring": eval_scoring,
    "language": eval_language,
    "search": eval_search,
    "agent": eval_agent,
}


def run_case(llm: LLM, suite: str, case: dict[str, Any]) -> CaseResult:
    error = False
    with llm.tracer.span(f"eval:{suite}/{case['id']}", "task") as root:
        try:
            passed, detail = SUITES[suite](llm, case)
        except Exception as exc:  # noqa: BLE001 - one broken case must not lose the rest of the run
            passed, detail, error = False, f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS], True
            root.error = detail
    spans = llm.tracer.for_trace(root.trace_id)
    waited = sum(s.attributes.get("wait_ms", 0.0) for s in spans)
    calls = [s.attributes for s in spans if s.kind == "llm" and "input_tokens" in s.attributes]
    costs = [c["cost_usd"] for c in calls]
    # Embedding usage is not priced, so a case without priced LLM calls has no known cost.
    known = bool(costs) and None not in costs
    return CaseResult(
        model=llm.model,
        suite=suite,
        case=case["id"],
        passed=passed,
        detail=detail,
        error=error,
        latency_ms=round(root.latency_ms - waited, 2),
        input_tokens=sum(c["input_tokens"] for c in calls),
        output_tokens=sum(c["output_tokens"] for c in calls),
        cost_usd=sum(costs) if known else None,
    )


def percentile(values: list[float], pct: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[pct - 1]


def markdown(results: list[CaseResult], started: str) -> str:
    lines = [
        "# WordFlow eval report",
        "",
        f"Run at {started}. Latency is time per case, excluding rate-limit waits.",
        "LLM cost excludes embedding calls; `n/a` means no price is configured or no LLM was used.",
        "",
        "| Model | Suite | Passed | Errors | p50 latency | p95 latency | Tokens in/out | LLM cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, suite in dict.fromkeys((r.model, r.suite) for r in results):
        group = [r for r in results if (r.model, r.suite) == (model, suite)]
        latencies = [r.latency_ms for r in group]
        costs = [r.cost_usd for r in group]
        cost = "n/a" if None in costs else f"${sum(costs):.5f}"
        lines.append(
            f"| {model} | {suite} | {sum(r.passed for r in group)}/{len(group)} "
            f"| {sum(r.error for r in group)} "
            f"| {percentile(latencies, 50):.0f} ms | {percentile(latencies, 95):.0f} ms "
            f"| {sum(r.input_tokens for r in group)}/{sum(r.output_tokens for r in group)} "
            f"| {cost} |"
        )
    failures = [r for r in results if not r.passed]
    if failures:
        lines += ["", "## Failures", ""]
        lines += [f"- `{r.model}` {r.suite}/{r.case}: {r.detail}" for r in failures]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", help="repeat to compare models")
    parser.add_argument("--suite", action="append", choices=list(SUITES))
    parser.add_argument("--repeat", type=int, default=1, help="runs per case")
    parser.add_argument("--workers", type=int, default=4, help="cases to run in parallel")
    parser.add_argument("--out", type=Path, default=HERE / "reports")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="exit 1 below this")
    args = parser.parse_args(argv)
    if args.repeat < 1 or args.workers < 1:
        parser.error("--repeat and --workers must be at least 1")

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    tracer = Tracer(args.out / f"{stamp}-traces.jsonl")
    try:
        llms = [
            LLM(model=m, tracer=tracer) for m in dict.fromkeys(args.model or [config.model_name()])
        ]
    except config.ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    jobs = [
        (llm, suite, case)
        for llm in llms
        for suite in args.suite or SUITES
        for case in cases[suite]
        for _ in range(args.repeat)
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda job: run_case(*job), jobs))

    report = markdown(results, now.isoformat(timespec="seconds"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{stamp}.md").write_text(report, encoding="utf-8")
    (args.out / f"{stamp}.json").write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report)
    print(f"Saved to {args.out / stamp}.md, .json and -traces.jsonl")
    pass_rate = sum(r.passed for r in results) / len(results)
    return 1 if any(r.error for r in results) or pass_rate < args.min_pass_rate else 0


if __name__ == "__main__":
    sys.exit(main())
