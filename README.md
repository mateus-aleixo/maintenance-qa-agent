# maintenance-qa-agent

[![ci](https://github.com/mateus-aleixo/maintenance-qa-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mateus-aleixo/maintenance-qa-agent/actions/workflows/ci.yml)

Question answering over industrial maintenance manuals that declines the questions it
can't answer. Retrieval finds the excerpts, a Qwen2.5 model answers with citations, and a
confidence gate calibrated with conformal risk control decides whether the answer goes
out. Retrieval and the gate run live on AWS Lambda.

## Results

Thresholds are fitted on one half of a 100-question pool. The table is for the 3B
generator, on the other half.

| risk | without the gate | with the gate | target |
|---|---|---|---|
| answering a question the manuals can't answer | 0.260 (13 of 50) | 0.031 (1 of 32 answered) at 64% coverage | met at α = 0.1 |
| any mistake (unanswerable or wrong) | 0.540 (27 of 50) | 0.312 (10 of 32 answered) at 64% coverage | met at α = 0.4, not at 0.2 |

These rates count every reply as an answer, including INSUFFICIENT EVIDENCE. The 3B gave
that reply to all 13 unanswerable test questions. Counting it as declined, the model alone
answers 30 of 50 with 8 wrong (0.267), and with the gate 28 with 7 wrong (0.250). α is a
target checked on held-out questions. It carries no finite-sample guarantee.

The gate is only as good as the score it ranks answers by. A score that the model writes as
text took just 9 distinct values, so coverage could only move in big steps. Reading P(YES)
from the token probabilities instead raised the ranking AUC from 0.697 to 0.821.

Model size helped the gate more than the answers. Under one fixed judge, the 14B generator
answered slightly worse than the 7B (28 of the 75 answerable questions wrong, against 26). All
three models reply INSUFFICIENT EVIDENCE to all 25 unanswerable questions, but the 14B scores
those replies lowest, and it is the only one that reaches α = 0.2: it answers 15 of the 50 test
questions (30% coverage), 2 of them wrongly. The judge has to stay fixed in a comparison like
this, because the 7B judge is stricter than the 3B and 14B ones.

[docs/results.md](docs/results.md) has the full tables and the experiments behind them.

## How it works

- Hybrid retrieval: BM25 from SQLite FTS5 plus dense vectors from bge-small-en-v1.5, merged
  with reciprocal rank fusion. Everything lives in one SQLite file.
- The agent loop, tools and guardrails are plain Python, without LangChain. One tool calls
  the live remaining-useful-life API from
  [turbofan-rul](https://github.com/mateus-aleixo/turbofan-rul).
- CI checks that the guard flags known injection patterns and fences retrieved text
  (`evals/injection_cases.jsonl`).
- I tested a pretrained cross-encoder reranker and left it out. It added 0.02 to recall@5
  for 899 ms per query.
- The corpus is public-domain US Army technical manuals, downloaded by
  `scripts/fetch_corpus.py`.

More in [docs/architecture.md](docs/architecture.md) and the
[model card](docs/model-card.md).

## Live API

[`https://245evfkghe.execute-api.eu-west-1.amazonaws.com`](https://245evfkghe.execute-api.eu-west-1.amazonaws.com/docs)

    API=https://245evfkghe.execute-api.eu-west-1.amazonaws.com
    curl "$API/retrieve?q=What+happens+if+the+thermostat+fails%3F&k=3"
    curl "$API/gate?score=0.05"     # -> abstain, below the calibrated threshold

The service is FastAPI over onnxruntime, with no PyTorch. The embedding model is exported to
ONNX and checked against sentence-transformers (largest difference 2.3e-07) before it
ships. `/ask` always declines, because the 14B generator doesn't fit in Lambda and isn't
hosted. See [docs/deploy.md](docs/deploy.md).

## Two follow-up studies

- [Retrieval at scale](docs/scale.md): the same code on MS MARCO, up to 8.8 million passages. An
  HNSW index returns 94% of the exact top 10 in 1.3 ms.
- [Fine-tuning against prompting](docs/finetune.md): QLoRA on Qwen2.5-3B, trained on a 6 GB
  GPU. Prompting stayed ahead.

## Running it

    uv sync --all-extras
    uv run pytest                    # no network, no models
    uv run python scripts/fetch_corpus.py
    uv run python -m conformal_rag --embedder bge ingest data/raw/*.pdf
    CRAG_LLM=ollama uv run python -m conformal_rag --embedder bge ask "What happens if the thermostat fails?"

Without `CRAG_LLM`, a stub replies with fixed text, so the tests and CI need no model.
`CRAG_LLM=openai` uses any OpenAI-compatible endpoint. `ask --gate runs/gate_v3_14b.json` adds
the gate, which was fitted for `CRAG_OLLAMA_MODEL=qwen2.5:14b-instruct`.

MIT licence.
