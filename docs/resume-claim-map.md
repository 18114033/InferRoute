# InferRoute resume-claim map

This map separates claims that the repository demonstrates from claims that require a real model, hardware, or historical evidence.

| Resume point | Local evidence in this project | Honest limitation |
|---|---|---|
| Python tool for inference benchmarking | `inferroute/core.py` and the `benchmark` CLI | The included backend is deterministic; real model adapters still need to be connected. |
| Transformers, llama.cpp/GGUF, and hosted API comparison | `inferroute/adapters.py`, `configured-benchmark`, and `examples/inferroute.backends.example.json` provide one config-driven benchmark path | Install/use each backend separately; hosted APIs may cost money, and actual local results must be run on the target Mac. |
| FP16/API vs INT4 GGUF comparison | `examples/inferroute.gguf-fp16-int4.json` fixes the same model family/revision and identical benchmark workload | The comparison is configured but not executed until both local GGUF files and llama.cpp are present. |
| TTFT, generation tokens/sec, p95 latency | Streaming local adapters record first emitted output; Transformers uses `TextIteratorStreamer`; benchmark reports trial samples separately | llama.cpp TTFT is first emitted output bytes from the CLI stream; validate CLI build behavior before calling it token-exact. |
| Memory usage | Reports process high-water RSS and request delta; llama.cpp records completed child-process high-water RSS | RSS is OS-level and platform-dependent; it is not a GPU allocator trace. |
| Prompt length and input/output cost/query | Provider/tokenizer token counts when available, explicit input/output price fields, and total cost summaries | llama.cpp fallback input/output counts are word estimates unless a tokenizer is added. |
| Rule-based model routing | `prompt_features()`, `route_decision()`, and `chat` CLI | This is an explainable policy, not a learned semantic classifier; real routing quality must be evaluated on a labeled workload. |
| QA regression validation | `evaluate` CLI and `examples/qa.jsonl` | The sample set is intentionally small and should be expanded. |
| Benchmark reports from repeated runs | JSON and Markdown report writers | Run multiple trials and preserve hardware/model configuration for a stronger report. |

## How to defend the project

1. Run the offline commands and explain the interface, metrics, routing policy, and report format.
2. Add one real local model backend and rerun the same JSONL queries.
3. Record hardware, model revision, quantization, context length, warm-up count, trial count, and seed.
4. Report medians and p95 over repeated runs; do not copy benchmark numbers from another machine.

## Real OpenAI path

The `chat` command uses `OpenAIChatBackend`, streams the response, captures the first content delta for TTFT, records API usage when the final usage chunk is returned, and reports the selected model plus routing reasons. Keep API keys in environment variables and never commit them.
