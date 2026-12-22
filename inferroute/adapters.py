"""Optional adapters for real local or HTTP inference.

Imports are lazy so the default offline workflow needs only the Python standard library.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, Optional

from .core import Generation, InferenceBackend, child_peak_rss_mb, process_rss_mb


class LlamaCppBackend(InferenceBackend):
    """Run a local llama.cpp-compatible binary against a GGUF model."""

    def __init__(self, executable: str, model_path: str, name: str = "llama.cpp", cost_per_1k_tokens: float = 0.0, input_cost_per_1k_tokens: float = 0.0, model_family: str = "", quantization: str = ""):
        self.executable = executable
        self.model_path = model_path
        self.name = name
        self.output_cost_per_1k = cost_per_1k_tokens
        self.input_cost_per_1k = input_cost_per_1k_tokens
        self.model_family = model_family
        self.quantization = quantization

    def generate(self, prompt: str, max_tokens: int = 64) -> Generation:
        started = time.perf_counter()
        before = process_rss_mb()
        process = subprocess.Popen([self.executable, "-m", self.model_path, "-p", prompt, "-n", str(max_tokens), "--no-display-prompt"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        pieces = []
        first_output_at = None
        assert process.stdout is not None
        while True:
            chunk = process.stdout.read(4096)
            if not chunk:
                break
            if first_output_at is None and chunk:
                first_output_at = time.perf_counter()
            pieces.append(chunk.decode("utf-8", errors="replace"))
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
        if return_code:
            raise RuntimeError("llama.cpp failed with code %s: %s" % (return_code, stderr[-1000:]))
        finished = time.perf_counter()
        text = "".join(pieces).strip()
        output_tokens = len(text.split())
        latency_ms = (finished - started) * 1000
        child_peak = child_peak_rss_mb()
        return Generation(text=text, ttft_ms=((first_output_at or finished) - started) * 1000, latency_ms=latency_ms, output_tokens=output_tokens, memory_mb=child_peak, input_tokens=len(prompt.split()), finish_reason="stop", memory_delta_mb=max(0.0, child_peak - before), token_count_source="word-estimate")


class TransformersBackend(InferenceBackend):
    """Use a locally downloaded Hugging Face causal language model."""

    def __init__(self, model_name: str, name: Optional[str] = None, cost_per_1k_tokens: float = 0.0, input_cost_per_1k_tokens: float = 0.0, model_family: str = "", quantization: str = ""):
        self.name = name or model_name
        self.output_cost_per_1k = cost_per_1k_tokens
        self.input_cost_per_1k = input_cost_per_1k_tokens
        self.model_family = model_family
        self.quantization = quantization
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install transformers and torch to use TransformersBackend") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

    def generate(self, prompt: str, max_tokens: int = 64) -> Generation:
        import threading
        from queue import Empty
        from transformers import TextIteratorStreamer

        started = time.perf_counter()
        before = process_rss_mb()
        inputs = self.tokenizer(prompt, return_tensors="pt")
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_args = dict(**inputs, max_new_tokens=max_tokens, streamer=streamer)
        worker = threading.Thread(target=self.model.generate, kwargs=generation_args)
        worker.start()
        pieces = []
        first_token_at = None
        for piece in streamer:
            if piece and first_token_at is None:
                first_token_at = time.perf_counter()
            pieces.append(piece)
        worker.join()
        finished = time.perf_counter()
        text = "".join(pieces).strip()
        output_tokens = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        latency_ms = (finished - started) * 1000
        return Generation(text, ((first_token_at or finished) - started) * 1000, latency_ms, output_tokens, process_rss_mb(), int(inputs["input_ids"].shape[-1]), 0.0, "stop", max(0.0, process_rss_mb() - before), "tokenizer")


class OpenAICompatibleBackend(InferenceBackend):
    """Call an OpenAI-compatible local server or hosted endpoint.

    A local server such as Ollama, vLLM, or llama.cpp can be used without paid APIs.
    """

    def __init__(self, endpoint: str, model: str, api_key: str = "", name: str = "http-api", cost_per_1k_tokens: float = 0.0, input_cost_per_1k_tokens: float = 0.0):
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.name = name
        self.output_cost_per_1k = cost_per_1k_tokens
        self.input_cost_per_1k = input_cost_per_1k_tokens

    def generate(self, prompt: str, max_tokens: int = 64) -> Generation:
        payload = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        started = time.perf_counter()
        with urllib.request.urlopen(request) as response:
            body: Dict[str, Any] = json.loads(response.read().decode("utf-8"))
        finished = time.perf_counter()
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        output_tokens = int(usage.get("completion_tokens", len(text.split())))
        latency_ms = (finished - started) * 1000
        return Generation(text=text, ttft_ms=latency_ms, latency_ms=latency_ms, output_tokens=output_tokens, memory_mb=process_rss_mb(), input_tokens=int(usage.get("prompt_tokens", len(prompt.split()))), finish_reason="stop", memory_delta_mb=0.0, token_count_source="provider" if usage else "word-estimate")


class OpenAIChatBackend(InferenceBackend):
    """OpenAI Chat Completions adapter with streamed TTFT measurement."""

    def __init__(self, model: str, api_key: Optional[str] = None, cost_per_1k_tokens: float = 0.0, input_cost_per_1k_tokens: float = 0.0, endpoint: str = "https://api.openai.com/v1/chat/completions"):
        self.name = model
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.output_cost_per_1k = cost_per_1k_tokens
        self.input_cost_per_1k = input_cost_per_1k_tokens
        self.endpoint = endpoint
        if not self.api_key:
            raise RuntimeError("Set OPENAI_API_KEY before using OpenAIChatBackend")

    def generate(self, prompt: str, max_tokens: int = 128) -> Generation:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        request = urllib.request.Request(self.endpoint, data=payload, headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}, method="POST")
        started = time.perf_counter()
        first_token_at = None
        pieces = []
        usage: Dict[str, int] = {}
        with urllib.request.urlopen(request, timeout=180) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content") or ""
                if delta and first_token_at is None:
                    first_token_at = time.perf_counter()
                pieces.append(delta)
        finished = time.perf_counter()
        text = "".join(pieces)
        output_tokens = int(usage.get("completion_tokens", len(text.split())))
        input_tokens = int(usage.get("prompt_tokens", len(prompt.split())))
        return Generation(text=text, ttft_ms=((first_token_at or finished) - started) * 1000, latency_ms=(finished - started) * 1000, output_tokens=output_tokens, memory_mb=process_rss_mb(), input_tokens=input_tokens, finish_reason="stop", memory_delta_mb=0.0, token_count_source="provider" if usage else "word-estimate")
