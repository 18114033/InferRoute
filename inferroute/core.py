from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from dataclasses import asdict, dataclass
from statistics import quantiles
import re
from typing import Dict, Iterable, List, Sequence


@dataclass
class Generation:
    text: str
    ttft_ms: float
    latency_ms: float
    output_tokens: int
    memory_mb: float
    input_tokens: int = 0
    finish_reason: str = "stop"
    memory_delta_mb: float = 0.0
    token_count_source: str = "estimated"


@dataclass
class Query:
    prompt: str
    expected: str = ""
    category: str = ""


class InferenceBackend:
    name = "backend"
    input_cost_per_1k = 0.0
    output_cost_per_1k = 0.0

    def generate(self, prompt: str, max_tokens: int = 64) -> Generation:
        raise NotImplementedError


def process_rss_mb() -> float:
    """Return process high-water RSS in MB; macOS reports bytes, Linux reports KB."""
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value / (1024 * 1024)
    return value / 1024


def child_peak_rss_mb() -> float:
    """Return peak RSS reported for completed child processes."""
    value = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    if sys.platform == "darwin":
        return value / (1024 * 1024)
    return value / 1024


class OfflineBackend(InferenceBackend):
    """Deterministic backend for repeatable, no-cost smoke tests."""

    def __init__(self, name: str, capability: str, cost_per_1k_tokens: float = 0.0, input_cost_per_1k_tokens: float = 0.0):
        self.name = name
        self.capability = capability
        self.output_cost_per_1k = cost_per_1k_tokens
        self.input_cost_per_1k = input_cost_per_1k_tokens

    def generate(self, prompt: str, max_tokens: int = 64) -> Generation:
        started = time.perf_counter()
        before = process_rss_mb()
        normalized = prompt.strip()
        if self.capability == "fast":
            answer = "Fast local response: " + normalized[:160]
        else:
            answer = "Reasoning-capable local response: " + normalized[:260]
        words = answer.split()[:max_tokens]
        answer = " ".join(words)
        first_token = time.perf_counter()
        finished = time.perf_counter()
        after = process_rss_mb()
        memory_delta = max(0.0, after - before)
        return Generation(
            text=answer,
            ttft_ms=(first_token - started) * 1000,
            latency_ms=(finished - started) * 1000,
            output_tokens=len(words),
            memory_mb=after,
            input_tokens=len(normalized.split()),
            memory_delta_mb=memory_delta,
            token_count_source="word-estimate",
        )


def prompt_features(prompt: str) -> Dict[str, object]:
    """Extract cheap, observable routing features without pretending to understand intent."""
    text = prompt.lower()
    words = prompt.split()
    return {
        "word_count": len(words),
        "has_code": "```" in prompt or bool(re.search(r"\b(def|class|SELECT|import|stack trace)\b", prompt, re.I)),
        "has_multiple_constraints": sum(prompt.count(marker) for marker in (" and ", ";", "1.", "2.", "first", "then")) >= 2,
        "has_long_context": len(words) > 120 or len(prompt) > 900,
        "requires_comparison": any(term in text for term in ("compare", "tradeoff", "versus", "difference between")),
        "requires_structured_output": any(term in text for term in ("json", "schema", "table", "return only")),
    }


def route_decision(prompt: str, fast_context_limit: int = 160, fast_score_limit: int = 2) -> Dict[str, object]:
    """Choose by context pressure and task complexity, with an explainable score."""
    features = prompt_features(prompt)
    score = 0
    reasons = []
    if features["word_count"] > fast_context_limit:
        score += 2
        reasons.append("prompt exceeds fast context budget")
    elif features["word_count"] > 60:
        score += 1
        reasons.append("prompt has elevated context length")
    for feature, label, weight in (("has_code", "code or stack-trace task", 2), ("has_multiple_constraints", "multiple constraints or steps", 1), ("has_long_context", "long context", 2), ("requires_comparison", "comparison/tradeoff task", 1), ("requires_structured_output", "structured-output requirement", 1)):
        if features[feature]:
            score += weight
            reasons.append(label)
    selected = "capable" if score > fast_score_limit else "fast"
    return {"backend": selected, "score": score, "reasons": reasons or ["within fast latency/cost policy"], "features": features}


def route_prompt(prompt: str) -> str:
    """Backward-compatible route helper used by the tests and offline CLI."""
    return str(route_decision(prompt)["backend"])


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[int(p) - 1]


def benchmark(queries: Iterable[Query], backends: Dict[str, InferenceBackend], max_tokens: int = 64, trials: int = 1, warmups: int = 0) -> Dict[str, object]:
    queries = list(queries)
    for backend in backends.values():
        for _ in range(max(0, warmups)):
            for query in queries:
                backend.generate(query.prompt, max_tokens=max_tokens)
    records: List[Dict[str, object]] = []
    for trial in range(max(1, trials)):
        for query in queries:
            for backend_name, backend in backends.items():
                result = backend.generate(query.prompt, max_tokens=max_tokens)
                records.append({
                    "trial": trial + 1,
                    "prompt": query.prompt,
                    "category": query.category,
                    "backend": backend_name,
                    "prompt_tokens": result.input_tokens or len(query.prompt.split()),
                    "output_tokens": result.output_tokens,
                    "ttft_ms": round(result.ttft_ms, 4),
                    "latency_ms": round(result.latency_ms, 4),
                    "generation_tokens_per_sec": round(result.output_tokens / max((result.latency_ms - result.ttft_ms) / 1000, 1e-9), 4),
                    "tokens_per_sec": round(result.output_tokens / max((result.latency_ms - result.ttft_ms) / 1000, 1e-9), 4),
                    "memory_peak_mb": round(result.memory_mb, 4),
                    "memory_delta_mb": round(result.memory_delta_mb, 4),
                    "token_count_source": result.token_count_source,
                    "input_cost_usd": round(getattr(backend, "input_cost_per_1k", 0.0) * (result.input_tokens or len(query.prompt.split())) / 1000, 8),
                    "output_cost_usd": round(getattr(backend, "output_cost_per_1k", 0.0) * result.output_tokens / 1000, 8),
                    "response": result.text,
                })
    summary: Dict[str, object] = {"trials": max(1, trials), "warmups_per_query": max(0, warmups), "query_count": len(queries), "records": records, "backends": {}}
    for backend_name in backends:
        rows = [row for row in records if row["backend"] == backend_name]
        latencies = [float(row["latency_ms"]) for row in rows]
        summary["backends"][backend_name] = {
            "queries": len(queries),
            "samples": len(rows),
            "mean_ttft_ms": round(sum(float(row["ttft_ms"]) for row in rows) / max(len(rows), 1), 4),
            "mean_generation_tokens_per_sec": round(sum(float(row["generation_tokens_per_sec"]) for row in rows) / max(len(rows), 1), 4),
            "p95_latency_ms": round(percentile(latencies, 95), 4),
            "peak_process_rss_mb": round(max((float(row["memory_peak_mb"]) for row in rows), default=0.0), 4),
            "total_input_cost_usd": round(sum(float(row["input_cost_usd"]) for row in rows), 8),
            "total_output_cost_usd": round(sum(float(row["output_cost_usd"]) for row in rows), 8),
            "total_cost_usd": round(sum(float(row["input_cost_usd"]) + float(row["output_cost_usd"]) for row in rows), 8),
        }
    return summary


def routed_run(query: Query, backends: Dict[str, InferenceBackend], max_tokens: int = 64) -> Dict[str, object]:
    selected = route_prompt(query.prompt)
    result = backends[selected].generate(query.prompt, max_tokens=max_tokens)
    return {"prompt": query.prompt, "selected_backend": selected, "route_reason": "rule-based lexical and length policy", **asdict(result)}


def load_jsonl(path: str) -> List[Query]:
    queries: List[Query] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                queries.append(Query(prompt=item["prompt"], expected=item.get("expected", ""), category=item.get("category", "")))
    return queries
