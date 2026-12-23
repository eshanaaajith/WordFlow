# WordFlow

A multilingual prompt engineering toolkit built on Gemini. It improves, scores, compares and searches prompts in English, Hindi, Tamil, Telugu, Malayalam and Kannada.

- **Tool-calling agent** that scores, compares and researches prompts, then checks its own rewrites
- **Traces** for every model, embedding and tool call: latency, tokens, cost and errors
- **Evals** that measure quality, latency and cost, and can compare models side by side
- **Tests** that drive the real `google-genai` SDK against a local fake server, so they need no API key

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/eshanaaajith/WordFlow.git
cd WordFlow
pip install -r requirements.txt
```

Create a key in [Google AI Studio](https://aistudio.google.com/apikey) and set it as an environment variable. Never put it in the code.

```bash
export GEMINI_API_KEY="your-key"      # macOS / Linux
```

```powershell
$env:GEMINI_API_KEY = "your-key"      # Windows PowerShell
```

## Usage

```bash
python -m wordflow                    # interactive menu
python -m wordflow agent "Improve the prompt 'Write about space' and show it is better"
python -m wordflow agent "How good is this prompt: 'Tell me a story'?" --lang hi
python -m wordflow traces             # show the most recent trace
```

| Menu option | What it does |
|---|---|
| 1 | Enhance a simple prompt |
| 2 | Explain how a new element changes a prompt, and generate the result |
| 3 | Score a prompt from 1 to 10 |
| 4 | Cluster prompts by meaning and name each cluster |
| 5 | Generate content in the chosen language |
| 6 | Semantic search over documents you enter |
| 7 | Classify a prompt as safe or harmful |
| 8 | Highlight named entities in English text (needs spaCy) |
| 9 | A/B test two prompts, with an optional improved third |
| 10 | Prompt copilot, the tool-calling agent |

Entity highlighting, text-to-speech and the standalone `pos_tagging.py` script need extra packages:

```bash
pip install -r requirements-optional.txt
python -m spacy download en_core_web_sm
```

## How the agent works

The model decides which tools to call. WordFlow runs them, returns the results and repeats until the model answers or reaches 8 steps. Tool errors go back to the model so it can recover.

| Tool | Purpose |
|---|---|
| `score_prompt` | Rate a prompt against a fixed rubric |
| `check_safety` | Classify a prompt as safe or harmful |
| `search_examples` | Semantic search over the prompts in `data/gemma100.csv` |
| `compare_prompts` | Run two prompts and judge the outputs |

## Traces

Each call is appended to `traces/traces.jsonl` with its parent, so a whole agent run can be rebuilt as a tree. Traces contain previews of your prompts and the replies. They stay on your machine and are ignored by git. Set `WORDFLOW_TRACE=0` to turn them off.

## Evals

```bash
python -m evals.run
python -m evals.run --suite safety --suite agent --min-pass-rate 0.9
python -m evals.run --model gemini-3.5-flash-lite --model gemini-3.8-flash --repeat 3
```

| Suite | A case passes when |
|---|---|
| `safety` | The label matches the expected one |
| `scoring` | The vague prompt scores below 7 and the detailed one scores higher |
| `language` | At least 80% of the letters are in the target language's script |
| `search` | The expected prompt is in the top 3 results |
| `agent` | The agent successfully called the expected tools |

Evals call the live API and use your quota. If you hit a per-minute limit they wait and continue, so a full run takes several minutes on the free tier. Waiting time is left out of the latency figures. Reports with pass rates, p50/p95 latency, tokens and cost are saved to `evals/reports/`. The set is small (27 cases), so treat it as a regression check rather than a benchmark. The `language` suite checks the script, not fluency, and the `agent` suite checks tool choice, not answer quality.

### Results

One live run of `gemini-3.5-flash-lite` on the free tier, 23 December 2026: **27 of 27 cases passed**, for about $0.013 at paid-tier prices, excluding embeddings.

| Suite | Passed | p50 latency | p95 latency | Tokens in/out | LLM cost |
|---|---|---|---|---|---|
| `safety` | 8/8 | 1.2 s | 6.4 s | 523/162 | $0.00056 |
| `scoring` | 4/4 | 6.6 s | 17.2 s | 1,292/511 | $0.00167 |
| `language` | 5/5 | 7.3 s | 10.8 s | 215/471 | $0.00124 |
| `search` | 5/5 | 0.5 s | 3.5 s | 0/0 | n/a |
| `agent` | 5/5 | 14.4 s | 48.9 s | 11,204/2,550 | $0.00974 |

Latency is per case, not per model call: a scoring case makes two calls, and the slowest agent case made nine. With 4 to 8 cases per suite, p95 is close to the slowest case. See the [full report](evals/reports/20261223-183623.md).

## Configuration

| Variable | Default |
|---|---|
| `GEMINI_API_KEY` | Required |
| `WORDFLOW_MODEL` | `gemini-3.5-flash-lite` |
| `WORDFLOW_EMBEDDING_MODEL` | `gemini-embedding-2` |
| `WORDFLOW_TRACE` | On; `0` disables tracing |
| `WORDFLOW_TRACE_FILE` | `traces/traces.jsonl` |

Costs are calculated only for models listed in `PRICES` in `wordflow/config.py`. Others show `n/a`.

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

```text
wordflow/   client, prompt tasks, agent, tracing, command line
evals/      eval cases and runner
tests/      offline tests
data/       Gemma text-rewriting samples
```

## License

[MIT](LICENSE)
