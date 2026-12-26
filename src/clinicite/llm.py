"""LLM backends behind one tiny interface.

* ``OpenAICompatibleLLM`` – any OpenAI-style endpoint. On Kaggle run
  ``vllm serve <model>`` and point ``base_url`` at http://localhost:8000/v1.
* ``VLLMOfflineLLM`` – in-process vLLM with batched generation (fastest for a benchmark).
* ``ScriptedLLM`` – deterministic responses for tests and offline demos.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from clinicite.utils import require

Message = dict[str, str]


class LLM(Protocol):
    name: str

    def chat(self, messages: list[Message], temperature: float = 0.0, max_tokens: int = 1024) -> str: ...

    def chat_batch(
        self, batch: Sequence[list[Message]], temperature: float = 0.0, max_tokens: int = 1024
    ) -> list[str]: ...


class _BatchMixin:
    def chat_batch(self, batch, temperature=0.0, max_tokens=1024):
        return [self.chat(m, temperature=temperature, max_tokens=max_tokens) for m in batch]


class OpenAICompatibleLLM(_BatchMixin):
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY",
                 seed: int | None = 0):
        openai = require("openai", "llm")
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.name = model
        self.model = model
        self.seed = seed

    def chat(self, messages, temperature=0.0, max_tokens=1024):
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature,
            max_tokens=max_tokens, seed=self.seed,
        )
        return r.choices[0].message.content or ""


class VLLMOfflineLLM:
    def __init__(self, model: str, tensor_parallel_size: int = 1, max_model_len: int = 8192,
                 gpu_memory_utilization: float = 0.9, quantization: str | None = None, seed: int = 0):
        vllm = require("vllm", "llm")
        self.vllm = vllm
        self.name = model
        self.engine = vllm.LLM(
            model=model, tensor_parallel_size=tensor_parallel_size, max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization, quantization=quantization, seed=seed,
        )

    def chat_batch(self, batch, temperature=0.0, max_tokens=1024):
        params = self.vllm.SamplingParams(temperature=temperature, max_tokens=max_tokens)
        outs = self.engine.chat(list(batch), params, use_tqdm=True)
        return [o.outputs[0].text for o in outs]

    def chat(self, messages, temperature=0.0, max_tokens=1024):
        return self.chat_batch([messages], temperature, max_tokens)[0]


class ScriptedLLM(_BatchMixin):
    """Returns canned responses. ``responder`` gets the message list and returns text."""

    def __init__(self, responder: Callable[[list[Message]], str] | list[str], name: str = "scripted"):
        self.name = name
        self.calls: list[list[Message]] = []
        if isinstance(responder, list):
            queue = list(responder)
            self._respond = lambda _m: queue.pop(0)
        else:
            self._respond = responder

    def chat(self, messages, temperature=0.0, max_tokens=1024):
        self.calls.append(messages)
        return self._respond(messages)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in an LLM response (tolerates fences and chatter)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for open_c, close_c in (("{", "}"), ("[", "]")):
            start = cand.find(open_c)
            while start != -1:
                depth, in_str, esc = 0, False, False
                for i in range(start, len(cand)):
                    ch = cand[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == open_c:
                        depth += 1
                    elif ch == close_c:
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(cand[start : i + 1])
                            except json.JSONDecodeError:
                                break
                start = cand.find(open_c, start + 1)
    raise ValueError(f"No JSON found in LLM output: {text[:200]!r}")


def build_llm(spec: str, **kw) -> LLM:
    """``openai:<model>@<base_url>`` | ``vllm:<model>`` | ``scripted``."""
    kind, _, rest = spec.partition(":")
    if kind == "openai":
        model, _, url = rest.partition("@")
        return OpenAICompatibleLLM(model, base_url=url or "http://localhost:8000/v1", **kw)
    if kind == "vllm":
        return VLLMOfflineLLM(rest, **kw)
    raise ValueError(f"Unknown LLM spec {spec!r}")
