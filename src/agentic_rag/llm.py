"""Provider-agnostic LLM client.

Supported providers (set ``LLM_PROVIDER``):
  * ``anthropic`` - Claude models (needs ANTHROPIC_API_KEY)
  * ``openai``    - OpenAI-compatible chat API (needs OPENAI_API_KEY, optional OPENAI_BASE_URL)
  * ``ollama``    - local open-source models via Ollama (free, runs on your machine)
  * ``offline``   - deterministic heuristic model, no network or key; used for demos and tests

Only ``requests`` is used, so no vendor SDK is required.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod

from agentic_rag.ingest import split_sentences
from agentic_rag.text import tokenize

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.1",
}


class LLM(ABC):
    name = "base"

    @abstractmethod
    def complete(self, system: str, prompt: str, task: str = "general") -> str:
        """Return the model's text reply. ``task`` lets the offline model pick a heuristic."""


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(self, model: str, temperature: float, max_tokens: int):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")

    def complete(self, system: str, prompt: str, task: str = "general") -> str:
        import requests

        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=120,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])


class OpenAILLM(LLM):
    name = "openai"

    def __init__(self, model: str, temperature: float, max_tokens: int):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.api_key = os.environ.get("OPENAI_API_KEY")
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

    def complete(self, system: str, prompt: str, task: str = "general") -> str:
        import requests

        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class OllamaLLM(LLM):
    name = "ollama"

    def __init__(self, model: str, temperature: float, max_tokens: int):
        self.model, self.temperature = model, temperature
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")

    def complete(self, system: str, prompt: str, task: str = "general") -> str:
        import requests

        r = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": self.temperature},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


class OfflineLLM(LLM):
    """A transparent, rule-based stand-in for an LLM.

    It lets the whole agent pipeline run end-to-end without any API key: the
    planner splits compound questions, the writer extracts the most relevant
    sentences (with citations) and the critic scores grounding numerically.
    """

    name = "offline"

    def complete(self, system: str, prompt: str, task: str = "general") -> str:
        if task == "plan":
            return self._plan(prompt)
        if task == "answer":
            return self._answer(prompt)
        if task == "critique":
            return json.dumps({"verdict": "defer", "reason": "offline model defers to numeric grounding score"})
        if task == "rewrite":
            return _extract_tag(prompt, "question")
        return ""

    @staticmethod
    def _plan(prompt: str) -> str:
        question = _extract_tag(prompt, "question")
        parts = re.split(r"\?\s+|\s+and\s+(?=(?:what|how|why|when|where|which|who|is|are|does|do|can)\b)",
                         question, flags=re.I)
        subs = [p.strip(" ?") + "?" for p in parts if len(p.split()) >= 3]
        return json.dumps({"sub_questions": subs or [question]})

    @staticmethod
    def _answer(prompt: str) -> str:
        question = _extract_tag(prompt, "question")
        q_terms = set(tokenize(question))
        scored = []
        for m in re.finditer(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\Z)", _extract_tag(prompt, "context"), re.S):
            cid, body = m.group(1), m.group(2)
            for order, sent in enumerate(split_sentences(body)):
                terms = set(tokenize(sent))
                if len(terms) < 3:
                    continue
                overlap = len(q_terms & terms) / (len(q_terms) or 1)
                scored.append((overlap, -int(cid), -order, sent, cid))
        scored.sort(reverse=True)
        picked, seen = [], set()
        for overlap, _, _, sent, cid in scored:
            if overlap == 0 or sent in seen:
                continue
            seen.add(sent)
            picked.append(f"{sent.rstrip('.')} [{cid}].")
            if len(picked) == 3:
                break
        if not picked:
            return "I could not find this in the provided documents."
        return " ".join(picked)


def _extract_tag(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m.group(1).strip() if m else text.strip()


def build_llm(provider: str, model: str = "", temperature: float = 0.1, max_tokens: int = 1024) -> LLM:
    provider = provider.lower()
    if provider == "offline":
        return OfflineLLM()
    classes = {"anthropic": AnthropicLLM, "openai": OpenAILLM, "ollama": OllamaLLM}
    if provider not in classes:
        raise ValueError(f"Unknown LLM provider '{provider}'. Choose from: offline, {', '.join(classes)}")
    return classes[provider](model or DEFAULT_MODELS[provider], temperature, max_tokens)


def parse_json(text: str, default: dict) -> dict:
    """Pull the first JSON object out of an LLM reply (models often wrap JSON in prose or code fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return default
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return default
