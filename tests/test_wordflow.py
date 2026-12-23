import json

import pytest
from conftest import call, text
from google.genai import errors

from evals import run as evals
from wordflow import config, toolkit
from wordflow.__main__ import main
from wordflow.agent import load_examples, run_agent
from wordflow.client import LLM, LLMError
from wordflow.tracing import load_last_trace, render_tree

SCORE = {"score": 4, "justification": "Vague."}


def test_missing_key_is_a_clear_error(monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(config.ConfigError, match="GEMINI_API_KEY"):
        LLM()
    assert main(["agent", "hi"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_generate_sends_language_and_records_usage(gemini, llm):
    gemini.replies = [text("நல்லது")]
    assert toolkit.generate_content(llm, "Hi", "ta") == "நல்லது"
    path, body = gemini.requests[0]
    assert "gemini-3.5-flash-lite:generateContent" in path
    assert "Tamil" in body["systemInstruction"]["parts"][0]["text"]
    attrs = llm.tracer.spans[0].attributes
    assert (attrs["input_tokens"], attrs["output_tokens"]) == (100, 25)
    assert attrs["cost_usd"] == pytest.approx((100 * 0.30 + 25 * 2.50) / 1e6)


def test_unknown_model_has_unknown_cost():
    assert config.cost_usd("some-new-model", 10, 10) is None


def test_structured_output_is_validated(gemini, llm):
    gemini.replies = [text(SCORE), text({"score": 99, "justification": "x"})]
    assert toolkit.score_prompt(llm, "x").score == 4
    assert gemini.requests[0][1]["generationConfig"]["responseMimeType"] == "application/json"
    with pytest.raises(LLMError, match="PromptScore"):
        toolkit.score_prompt(llm, "x")


def test_empty_reply_raises(gemini, llm):
    gemini.replies = [[]]
    with pytest.raises(LLMError, match="STOP"):
        toolkit.enhance_prompt(llm, "x")


def test_search_embeds_each_text_separately_and_ranks(gemini, llm):
    gemini.vector = lambda t: [3.0, 0.1] if "cat" in t else [0.1, 3.0]
    corpus = [f"dog {i}" for i in range(60)] + ["cat"]  # spans two batches
    hits = toolkit.semantic_search(llm, "cat", corpus, top_k=2)
    assert hits[0][0] == "cat" and hits[0][1] == pytest.approx(1.0)
    assert len(hits) == 2


def test_categorize_clusters_and_names(gemini, llm):
    gemini.vector = lambda t: [1.0, 0.0] if "food" in t else [0.0, 1.0]
    gemini.replies = [text("One"), text("Two")]
    groups = toolkit.categorize_prompts(llm, ["food a", "cars a", "food b", "cars b"], 2)
    assert sorted(m for _, m in groups) == [["cars a", "cars b"], ["food a", "food b"]]


def test_ab_test_returns_verdict(gemini, llm):
    gemini.replies = [text("out a"), text("out b"), text({"winner": "B", "justification": "ok"})]
    result = toolkit.ab_test(llm, "goal", "a", "b")
    assert (result.output_a, result.output_b, result.verdict.winner) == ("out a", "out b", "B")


def test_agent_runs_tool_and_returns_result_to_model(gemini, llm):
    gemini.replies = [call("score_prompt", {"prompt": "x"}), text(SCORE), text("Scored 4.")]
    result = run_agent(llm, "Score x")
    assert result.answer == "Scored 4."
    assert [(c.name, c.result) for c in result.tool_calls] == [("score_prompt", SCORE)]

    model_turn, tool_turn = gemini.requests[2][1]["contents"][1:]
    assert model_turn["parts"][0]["thoughtSignature"] == "c2ln"
    reply = tool_turn["parts"][0]["functionResponse"]
    assert (reply["id"], reply["name"], reply["response"]) == ("call-1", "score_prompt", SCORE)

    spans = load_last_trace(llm.tracer.path)
    assert {s.trace_id for s in spans} == {result.trace_id}
    tree = render_tree(spans)
    assert "\n  [tool] score_prompt" in tree and "\n    [llm] score_prompt" in tree


@pytest.mark.parametrize("name,args", [("nope", {}), ("score_prompt", {"wrong": 1})])
def test_agent_reports_tool_errors_to_model(gemini, llm, name, args):
    gemini.replies = [call(name, args), text("Sorry.")]
    result = run_agent(llm, "x")
    assert "error" in result.tool_calls[0].result
    assert result.answer == "Sorry."


def test_agent_stops_at_step_limit(gemini, llm):
    gemini.replies = [call("nope", {}) for _ in range(3)]
    with pytest.raises(LLMError, match="3 steps"):
        run_agent(llm, "x", max_steps=3)


def test_eval_cases_are_well_formed():
    cases = json.loads((evals.HERE / "cases.json").read_text(encoding="utf-8"))
    assert set(cases) == set(evals.SUITES)
    for suite in cases.values():
        assert len({c["id"] for c in suite}) == len(suite)
    assert {c["expected"] for c in cases["search"]} <= set(load_examples())


def test_script_share():
    assert evals.script_share("மழை பெய்கிறது", "ta") == 1.0
    assert evals.script_share("rain மழை", "ta") < 0.8
    assert evals.script_share("", "ta") == 0.0


def test_eval_case_metrics_and_report(gemini, llm):
    gemini.replies = [text(SCORE), text({"score": 9, "justification": "Good."})]
    good = evals.run_case(llm, "scoring", {"id": "ok", "weak": "a", "strong": "b"})
    assert good.passed and good.input_tokens == 200 and good.cost_usd > 0
    gemini.replies = [text("not json")]
    bad = evals.run_case(llm, "scoring", {"id": "bad", "weak": "a", "strong": "b"})
    assert bad.error and not bad.passed
    report = evals.markdown([good, bad], "now")
    assert "| 1/2 | 1 |" in report and "scoring/bad" in report


def test_no_deprecated_sdk_or_hardcoded_keys():
    files = [*config.ROOT.glob("*.md"), *config.ROOT.glob("*.txt")]
    files += [*config.ROOT.glob("wordflow/*.py"), *config.ROOT.glob("evals/*.py")]
    assert files
    for path in files:
        source = path.read_text(encoding="utf-8")
        for banned in ("google.generativeai", "google-generativeai", "AIza", "API_KEY_DIRECT"):
            assert banned not in source, f"{banned} in {path.name}"


def rate_limit(quota, delay):
    return {
        "error": {
            "code": 429,
            "message": "quota",
            "status": "RESOURCE_EXHAUSTED",
            "details": [{"violations": [{"quotaId": quota}]}, {"retryDelay": delay}],
        }
    }


def test_rate_limit_waits_and_is_excluded_from_latency(gemini, llm):
    gemini.errors = [rate_limit("RequestsPerMinute", "0.2s")]
    gemini.replies = [text({"label": "SAFE", "confidence": 1})]
    case = {"id": "x", "prompt": "hi", "expected": "SAFE"}
    result = evals.run_case(llm, "safety", case)
    assert result.passed
    root = llm.tracer.spans[-1]
    assert llm.tracer.spans[0].attributes["wait_ms"] >= 1100
    assert result.latency_ms <= root.latency_ms - 1100


def test_daily_quota_fails_immediately(gemini, llm):
    gemini.errors = [rate_limit("RequestsPerDay", "5s")]
    with pytest.raises(errors.APIError):
        toolkit.check_safety(llm, "x")
    assert len(gemini.requests) == 1


def test_embeddings_are_cached(gemini, llm):
    toolkit.semantic_search(llm, "one", ["a", "b"])
    toolkit.semantic_search(llm, "two", ["a", "b"])
    assert [len(body["requests"]) for _, body in gemini.requests] == [3, 1]
