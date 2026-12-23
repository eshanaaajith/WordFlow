"""Command line: `python -m wordflow [menu | agent REQUEST | traces]`."""

import argparse
import sys

from google.genai import errors

from . import config, ner, speech, toolkit
from .agent import AgentResult, run_agent
from .client import LLM, LLMError
from .config import LANGUAGES
from .tracing import load_last_trace, render_tree

MENU = """
--- MENU ---
1. Prompt Enhancement
2. Explain Influence & Generate Modified Content
3. Score Prompt Quality
4. Categorize Prompts (Clustering)
5. Generate Content
6. Semantic Search
7. Toxicity Check (Safety)
8. Advanced English NER Visualization (spaCy)
9. Prompt A/B Tester
10. Prompt Copilot (tool-calling agent)
11. Exit"""


def ask_int(question: str) -> int:
    while True:
        try:
            value = int(input(question))
            if value > 0:
                return value
        except ValueError:
            pass
        print("Please enter a positive number.")


def ask_language() -> str:
    print("\n--- Language Selection ---")
    for code, name in LANGUAGES.items():
        print(f"[{code}] {name}")
    while True:
        code = input("Enter the 2-letter code for your target language: ").strip().lower()
        if code in LANGUAGES:
            return code
        print("Invalid code.")


def offer_speech(text: str, lang: str) -> None:
    if speech.available() and input("Hear the output? (yes/no): ").strip().lower() == "yes":
        try:
            speech.speak(text, lang)
        except Exception as exc:  # noqa: BLE001 - audio back ends raise many unrelated types
            print(f"Playback failed: {exc}")


def print_agent_result(llm: LLM, result: AgentResult) -> None:
    print(f"\n{result.answer}\n\n--- Trace ---")
    print(render_tree(llm.tracer.for_trace(result.trace_id)))


def run_choice(llm: LLM, choice: str, lang: str) -> None:
    if choice == "1":
        text = toolkit.enhance_prompt(llm, input("Enter a simple prompt: "), lang)
        print(f"\n{text}")
        offer_speech(text, lang)
    elif choice == "2":
        prompt = input("Enter the base prompt: ")
        element = input("Enter the new element (e.g. 'The tone must be playful'): ")
        print(f"\nInfluence:\n{toolkit.explain_influence(llm, prompt, element, lang)}")
        print(f"\nGenerated content:\n{toolkit.generate_modified(llm, prompt, element, lang)}")
    elif choice == "3":
        result = toolkit.score_prompt(llm, input("Enter the prompt to score: "), lang)
        print(f"\nScore: {result.score}/10\n{result.justification}")
    elif choice == "4":
        count = ask_int("How many prompts? ")
        prompts = [input(f"Prompt {i + 1}: ") for i in range(count)]
        clusters = ask_int("How many clusters? ")
        for topic, members in toolkit.categorize_prompts(llm, prompts, clusters, lang):
            print(f"\n{topic} ({len(members)})")
            for member in members:
                print(f"  - {member}")
    elif choice == "5":
        text = toolkit.generate_content(llm, input("Enter the prompt: "), lang)
        print(f"\n{text}")
        offer_speech(text, lang)
    elif choice == "6":
        query = input("Enter the search query: ")
        count = ask_int("How many documents? ")
        corpus = [input(f"Document {i + 1}: ") for i in range(count)]
        for text, score in toolkit.semantic_search(llm, query, corpus, ask_int("Top results: ")):
            print(f"  [{score:.4f}] {text}")
    elif choice == "7":
        verdict = toolkit.check_safety(llm, input("Enter the prompt to check: "))
        print(f"\n{verdict.label} (confidence {verdict.confidence:.2f})")
    elif choice == "8":
        entities, path = ner.visualize(input("Enter English text: "))
        for text, label, explanation in entities:
            print(f"  {text:<20} {label:<10} {explanation}")
        print(f"Saved to {path}")
    elif choice == "9":
        goal = input("Overall goal: ")
        a, b = input("Prompt A: "), input("Prompt B: ")
        result = toolkit.ab_test(llm, goal, a, b, lang)
        print(f"\n--- Output A ---\n{result.output_a}\n\n--- Output B ---\n{result.output_b}")
        print(f"\nWinner: Prompt {result.verdict.winner}\n{result.verdict.justification}")
        if input("Synthesize an improved Prompt C? (yes/no): ").strip().lower() == "yes":
            print(f"\n{toolkit.synthesize_prompt(llm, goal, a, b, result.verdict, lang)}")
    elif choice == "10":
        print_agent_result(llm, run_agent(llm, input("What do you need? "), lang))
    else:
        print("Invalid choice. Please select a number between 1 and 11.")


def menu(llm: LLM) -> None:
    print("Multilingual Prompt Engineering Toolkit")
    lang = ask_language()
    while True:
        print(MENU)
        choice = input("Enter your choice (1-11): ").strip()
        if choice == "11":
            return
        try:
            run_choice(llm, choice, lang)
        except (errors.APIError, LLMError, RuntimeError) as exc:
            print(f"Error: {exc}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Windows consoles often default to a code page without Indic scripts.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="wordflow")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("menu", help="interactive menu (default)")
    agent = commands.add_parser("agent", help="run the tool-calling prompt copilot once")
    agent.add_argument("request")
    agent.add_argument("--lang", choices=list(LANGUAGES), default="en")
    commands.add_parser("traces", help="show the most recent trace")
    args = parser.parse_args(argv)

    if args.command == "traces":
        path = config.trace_path()
        spans = load_last_trace(path) if path else []
        print(render_tree(spans) if spans else "No traces recorded yet.")
        return 0
    try:
        llm = LLM()
        if args.command == "agent":
            print_agent_result(llm, run_agent(llm, args.request, args.lang))
        else:
            menu(llm)
    except (config.ConfigError, errors.APIError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
