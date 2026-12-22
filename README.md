# InferRoute

InferRoute has two jobs:

1. **Benchmark** different ways to run an LLM.
2. **Route** simple prompts to a fast model and complex prompts to a stronger model.

This folder is self-contained. Start with the offline path; it needs no API key or model download.

## 1. Run the offline version

From this folder:

```bash
python3 -m inferroute.cli route "What is the capital of France?"
python3 -m inferroute.cli benchmark \
  --queries examples/queries.jsonl \
  --output reports/offline
python3 -m unittest discover -s tests -v
```

The offline backend is only a software test harness. Its speed is not LLM performance.

## 2. Run the real OpenAI benchmark

Double-click `run_openai_benchmark.command`. It asks for your API key privately and compares the configured fast and capable OpenAI models across the same prompts.

It writes:

```text
reports/openai-real.json
reports/openai-real.md
```

The existing `reports/openai-real.*` files contain the real benchmark already executed. Their cost fields are zero because no prices were supplied.

## 3. Run a real QA regression

Double-click `run_openai_qa.command`. It runs the small dataset in `examples/inferroute-qa-real.jsonl` and writes `reports/openai-qa.json`.

## 4. Local Transformers/GGUF models

Install optional Transformers dependencies:

```bash
python3 -m pip install -r requirements-local.txt
```

Then edit `examples/inferroute.backends.example.json` with local model paths and run:

```bash
python3 -m inferroute.cli configured-benchmark \
  --config examples/inferroute.backends.example.json \
  --queries examples/queries.jsonl \
  --trials 3 \
  --warmups 1 \
  --output reports/local-models
```

For the fair FP16 vs INT4 comparison, use `examples/inferroute.gguf-fp16-int4.json`. Both entries must point to the same model family and revision. Record the Mac hardware in `examples/inferroute.hardware.example.json`.

## Files

- `inferroute/core.py`: metrics, benchmark loop, and routing policy.
- `inferroute/adapters.py`: OpenAI, Transformers, and llama.cpp adapters.
- `inferroute/cli.py`: commands.
- `inferroute/reports.py`: JSON and Markdown reports.
- `examples/`: prompts, QA data, and backend configurations.
- `docs/inferroute-evidence.md`: honest claim-to-evidence table.

## Important honesty rule

Only claim real-model metrics after the corresponding model and command actually run. The evidence document distinguishes offline results, the real OpenAI run, and unexecuted local-model experiments.

## Streamlit deployment

The Streamlit entrypoint is `streamlit_app.py`. On Streamlit Community Cloud, select this repository and set **Main file path** to `streamlit_app.py`. The app works offline by default. To enable OpenAI execution, add `OPENAI_API_KEY` in the app's Streamlit Secrets; never commit the key to GitHub.
