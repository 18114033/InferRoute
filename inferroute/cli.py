from __future__ import annotations

import argparse
import json

from .adapters import LlamaCppBackend, OpenAIChatBackend, TransformersBackend
from .core import OfflineBackend, Query, benchmark, load_jsonl, route_decision, routed_run
from .reports import write_report


def backends():
    return {"fast": OfflineBackend("fast", "fast"), "capable": OfflineBackend("capable", "capable")}


def read_backend_config(config_path):
    with open(config_path, encoding="utf-8") as handle:
        return json.load(handle)


def build_configured_backends(config_path):
    config = read_backend_config(config_path)
    specs = config["backends"]
    families = {spec.get("model_family") for spec in specs if spec.get("model_family")}
    quantized = [spec for spec in specs if spec.get("quantization")]
    if len(quantized) > 1 and len(families) != 1:
        raise ValueError("Quantized comparison backends must share exactly one model_family")
    result = {}
    for spec in specs:
        kind = spec["type"].lower().replace("-", "_")
        name = spec["name"]
        if kind == "transformers":
            result[name] = TransformersBackend(spec["model"], name=name, cost_per_1k_tokens=float(spec.get("cost_per_1k_output", 0.0)), input_cost_per_1k_tokens=float(spec.get("cost_per_1k_input", 0.0)), model_family=spec.get("model_family", ""), quantization=spec.get("quantization", ""))
        elif kind in ("llama_cpp", "llamacpp"):
            result[name] = LlamaCppBackend(spec.get("executable", "llama-cli"), spec["model"], name=name, cost_per_1k_tokens=float(spec.get("cost_per_1k_output", 0.0)), input_cost_per_1k_tokens=float(spec.get("cost_per_1k_input", 0.0)), model_family=spec.get("model_family", ""), quantization=spec.get("quantization", ""))
        elif kind in ("openai", "openai_chat"):
            result[name] = OpenAIChatBackend(spec["model"], cost_per_1k_tokens=float(spec.get("cost_per_1k_output", 0.0)), input_cost_per_1k_tokens=float(spec.get("cost_per_1k_input", 0.0)))
        elif kind == "offline":
            result[name] = OfflineBackend(name, spec.get("capability", "fast"))
        else:
            raise ValueError("Unsupported backend type: %s" % spec["type"])
    return result


def main():
    parser = argparse.ArgumentParser(description="Offline-first LLM inference benchmark and router")
    subparsers = parser.add_subparsers(dest="command", required=True)

    route_parser = subparsers.add_parser("route")
    route_parser.add_argument("prompt")

    benchmark_parser = subparsers.add_parser("benchmark")
    benchmark_parser.add_argument("--queries", required=True)
    benchmark_parser.add_argument("--output", default="reports/benchmark")
    benchmark_parser.add_argument("--max-tokens", type=int, default=64)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--dataset", required=True)
    evaluate_parser.add_argument("--output", default="reports/evaluation")

    chat_parser = subparsers.add_parser("chat", help="Route a prompt between two real OpenAI models")
    chat_parser.add_argument("prompt")
    chat_parser.add_argument("--fast-model", default="gpt-4.1-mini")
    chat_parser.add_argument("--capable-model", default="gpt-4.1")
    chat_parser.add_argument("--max-tokens", type=int, default=256)
    chat_parser.add_argument("--dry-run", action="store_true")

    openai_benchmark = subparsers.add_parser("openai-benchmark", help="Benchmark two OpenAI models on the same JSONL workload")
    openai_benchmark.add_argument("--queries", required=True)
    openai_benchmark.add_argument("--fast-model", default="gpt-4.1-mini")
    openai_benchmark.add_argument("--capable-model", default="gpt-4.1")
    openai_benchmark.add_argument("--fast-cost-per-1k-output", type=float, default=0.0)
    openai_benchmark.add_argument("--capable-cost-per-1k-output", type=float, default=0.0)
    openai_benchmark.add_argument("--fast-cost-per-1k-input", type=float, default=0.0)
    openai_benchmark.add_argument("--capable-cost-per-1k-input", type=float, default=0.0)
    openai_benchmark.add_argument("--output", default="reports/openai-benchmark")
    openai_benchmark.add_argument("--max-tokens", type=int, default=256)
    openai_benchmark.add_argument("--trials", type=int, default=1)

    configured = subparsers.add_parser("configured-benchmark", help="Benchmark backends from a JSON config")
    configured.add_argument("--config", required=True)
    configured.add_argument("--queries", required=True)
    configured.add_argument("--output", default="reports/configured-benchmark")
    configured.add_argument("--max-tokens", type=int, default=128)
    configured.add_argument("--trials", type=int, default=3)
    configured.add_argument("--warmups", type=int, default=1)

    qa_parser = subparsers.add_parser("configured-evaluate", help="Run a small QA regression set on configured backends")
    qa_parser.add_argument("--config", required=True)
    qa_parser.add_argument("--dataset", required=True)
    qa_parser.add_argument("--output", default="reports/configured-qa.json")
    qa_parser.add_argument("--max-tokens", type=int, default=128)
    qa_parser.add_argument("--warmups", type=int, default=1)

    args = parser.parse_args()
    if args.command == "chat":
        decision = route_decision(args.prompt)
        if args.dry_run:
            print(json.dumps(decision, indent=2))
            return
        selected_model = args.fast_model if decision["backend"] == "fast" else args.capable_model
        backend = OpenAIChatBackend(selected_model)
        result = backend.generate(args.prompt, max_tokens=args.max_tokens)
        print(json.dumps({"routing": decision, "model": selected_model, "text": result.text, "ttft_ms": result.ttft_ms, "latency_ms": result.latency_ms, "input_tokens": result.input_tokens, "output_tokens": result.output_tokens}, indent=2))
        return

    if args.command == "openai-benchmark":
        queries = load_jsonl(args.queries)
        available = {
            "fast": OpenAIChatBackend(args.fast_model, cost_per_1k_tokens=args.fast_cost_per_1k_output, input_cost_per_1k_tokens=args.fast_cost_per_1k_input),
            "capable": OpenAIChatBackend(args.capable_model, cost_per_1k_tokens=args.capable_cost_per_1k_output, input_cost_per_1k_tokens=args.capable_cost_per_1k_input),
        }
        result = benchmark(queries, available, max_tokens=args.max_tokens, trials=args.trials, warmups=0)
        result["configuration"] = {"models": {"fast": args.fast_model, "capable": args.capable_model}, "max_tokens": args.max_tokens}
        write_report(result, args.output)
        print(json.dumps(result["backends"], indent=2))
        return

    if args.command == "configured-benchmark":
        available = build_configured_backends(args.config)
        result = benchmark(load_jsonl(args.queries), available, max_tokens=args.max_tokens, trials=args.trials, warmups=args.warmups)
        config = read_backend_config(args.config)
        result["configuration"] = {"metadata": config.get("metadata", {}), "backends": [{key: value for key, value in spec.items() if key not in ("api_key",)} for spec in config["backends"]]}
        write_report(result, args.output)
        print(json.dumps(result["backends"], indent=2))
        return

    if args.command == "configured-evaluate":
        available = build_configured_backends(args.config)
        queries = load_jsonl(args.dataset)
        for backend in available.values():
            for _ in range(max(0, args.warmups)):
                for query in queries:
                    backend.generate(query.prompt, max_tokens=args.max_tokens)
        results = {name: [] for name in available}
        for name, backend in available.items():
            for query in queries:
                response = backend.generate(query.prompt, max_tokens=args.max_tokens)
                expected = query.expected.lower().strip()
                results[name].append({"prompt": query.prompt, "expected": query.expected, "response": response.text, "passed": not expected or expected in response.text.lower(), "ttft_ms": response.ttft_ms, "latency_ms": response.latency_ms, "input_tokens": response.input_tokens, "output_tokens": response.output_tokens})
        summary = {"questions": len(queries), "warmups_per_query": max(0, args.warmups), "backends": {name: {"passed": sum(1 for row in rows if row["passed"]), "accuracy": sum(1 for row in rows if row["passed"]) / max(len(rows), 1), "records": rows} for name, rows in results.items()}}
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(json.dumps(summary, indent=2))
        return

    available = backends()
    if args.command == "route":
        print(json.dumps(routed_run(Query(args.prompt), available), indent=2))
    elif args.command == "benchmark":
        result = benchmark(load_jsonl(args.queries), available, max_tokens=args.max_tokens)
        write_report(result, args.output)
        print(json.dumps(result["backends"], indent=2))
    else:
        rows = load_jsonl(args.dataset)
        routed = [routed_run(row, available) for row in rows]
        passed = sum(1 for row, result in zip(rows, routed) if not row.expected or row.expected.lower() in result["text"].lower())
        result = {"queries": len(rows), "passed": passed, "accuracy": passed / max(len(rows), 1), "records": routed}
        write_report(result, args.output)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
