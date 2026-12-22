# InferRoute evidence table

This table records what is implemented, what was executed in this workspace, and what remains unverified. It deliberately does not turn offline simulations into real-model measurements.

| Resume claim | Code and command | Actual result in this workspace | Remaining gap |
|---|---|---|---|
| Python tool benchmarks LLM inference | `inferroute/core.py`; `python3 -m inferroute.cli benchmark --queries examples/queries.jsonl --output reports/inferroute-final-offline` | Offline benchmark completed; report contains 4 queries, TTFT, generation throughput, p95 latency, RSS, token-source, and input/output cost fields | Offline backend is a harness, not an LLM. |
| Hugging Face Transformers backend | `inferroute/adapters.py:TransformersBackend`; `requirements-local.txt`; `configured-benchmark` | Adapter and CLI config path implemented; not executed here | `transformers` and `torch` are not installed in this environment; no real Transformers numbers claimed. |
| llama.cpp/GGUF backend | `inferroute/adapters.py:LlamaCppBackend`; `examples/inferroute.gguf-fp16-int4.json` | Streaming subprocess path and child-process RSS measurement implemented; `llama-cli` not found here | Download/build llama.cpp and provide GGUF files before claiming execution. |
| Hosted API backend | `inferroute/adapters.py:OpenAIChatBackend`; `openai-benchmark` | Streaming parser and provider token usage support implemented | `OPENAI_API_KEY` was not set; no API calls or spend occurred here. |
| Accurate streaming TTFT | Transformers uses `TextIteratorStreamer`; llama.cpp records first non-empty streamed output; OpenAI records first non-empty SSE content delta | Code path implemented; offline tests cover the surrounding benchmark contract | Validate emitted-output semantics against the exact llama.cpp build; CLI output is first emitted bytes rather than tokenizer-level token boundaries. |
| Generation throughput | `generation_tokens_per_sec = output_tokens / (latency - TTFT)` | Reported as `generation_tokens_per_sec`; legacy `tokens_per_sec` retained as an alias | Offline values are not meaningful model performance. |
| Meaningful memory measurement | `process_rss_mb()` and `child_peak_rss_mb()` in `inferroute/core.py` | Offline report records process peak RSS and request delta; GGUF path records child high-water RSS | Not a GPU allocator trace; real model runs are required. |
| FP16 versus INT4 GGUF | `examples/inferroute.gguf-fp16-int4.json`; same `model_family`, same prompts, same trials/warmups; config validator | Fair comparison setup exists and rejects mismatched model families | No matching FP16/INT4 files or llama.cpp executable were available, so no comparison result is claimed. |
| Input/output token cost accounting | `Generation.input_tokens`; backend input/output prices; report totals | Offline report shows explicit zero costs because no price was configured; provider/tokenizer counts are supported | Set current prices and run a real backend; llama.cpp fallback counts are estimates. |
| Trial/warmup correctness | `benchmark(... trials=..., warmups=...)` | Warmups are excluded; reports show `query_count`, `samples`, `trials`, and `warmups_per_query` | Real performance conclusions require multiple completed trials on fixed hardware. |
| Small real-model QA regression | `examples/inferroute-qa-real.jsonl`; `configured-evaluate` | Offline smoke evaluation executed: 4 questions, 0.25 accuracy for each simulated backend; this is not a real-model result | Run against a downloaded local model or OpenAI backend and preserve the generated JSON. |

## Executed validation

- `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v`: **11 tests passed**.
- Offline benchmark: **4 queries**, one trial, zero warmups, completed successfully.
- Offline QA: **4 questions**, one warmup per query; simulated accuracy **0.25** for each backend.
- Real-model benchmark: **not executed** because `OPENAI_API_KEY`, `llama-cli`, Transformers, and Torch were unavailable.

After the user ran the local API script, `reports/openai-real.json` contains an actual 3-trial, 4-query, 2-model OpenAI run. It records provider token counts, streamed TTFT, latency, and generation throughput. Its cost fields are zero because no current input/output prices were supplied; this is not evidence of zero API cost.
