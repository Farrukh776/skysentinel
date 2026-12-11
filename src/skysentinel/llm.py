"""Groq LLM client with a fallback chain and full call logging (D6).

chain: primary model -> fallback model -> caller's template (never raises).
Every attempt is recorded (prompt, response, latency, status) so the Agent call log and
the failure log can be written to the Feature Store.
"""
from __future__ import annotations

import json
import time
import uuid

import requests

from .config import settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMResult:
    def __init__(self, text: str | None, source: str, calls: list[dict]):
        self.text = text          # final text (from a model or the template)
        self.source = source      # model name, or "template"
        self.calls = calls        # one dict per attempt (for the agent call log)

    @property
    def used_fallback(self):
        return self.source == "template" or self.source != settings.groq_model


def _attempt(model: str, system: str, user: str, max_tokens: int, timeout: float) -> str:
    if not settings.groq_key:
        raise RuntimeError("GROQ_API_KEY not set")
    r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {settings.groq_key}"}, timeout=timeout, json={
        "model": model, "max_tokens": max_tokens, "temperature": 0.4, "reasoning_effort": "low",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    text = (r.json()["choices"][0]["message"].get("content") or "")
    # models like narrow/no-break spaces ("19.4 °C"); plain spaces display safely everywhere
    text = text.replace(" ", " ").replace(" ", " ").replace(" ", " ").strip()
    if not text:
        raise RuntimeError("empty response (token budget used up by reasoning?)")
    return text


def chat(agent: str, system: str, user: str, template: str, validate=None, max_tokens=900,
         timeout=25.0, models: list[str] | None = None) -> LLMResult:
    """Ask the chain of models; return the first response that passes `validate(text)`.
    If every model fails, return `template` with source="template"."""
    models = models or [settings.groq_model, settings.groq_fallback_model]
    calls = []
    for model in models:
        t0 = time.time()
        rec = {"call_id": uuid.uuid4().hex, "agent": agent, "model": model, "prompt": f"{system}\n---\n{user}",
               "created_at": time.time()}
        try:
            text = _attempt(model, system, user, max_tokens, timeout)
            if validate is not None:
                validate(text)
            rec |= {"response": text, "latency_ms": int((time.time() - t0) * 1000), "status": "ok", "error": ""}
            calls.append(rec)
            return LLMResult(text, model, calls)
        except Exception as e:  # network, HTTP, empty or invalid output: try the next model
            rec |= {"response": "", "latency_ms": int((time.time() - t0) * 1000), "status": "error",
                    "error": f"{type(e).__name__}: {e}"[:500]}
            calls.append(rec)
    calls.append({"call_id": uuid.uuid4().hex, "agent": agent, "model": "template", "prompt": "",
                  "response": template, "latency_ms": 0, "status": "fallback",
                  "error": "all models failed; template used", "created_at": time.time()})
    return LLMResult(template, "template", calls)


def parse_json(text: str):
    """Parse a JSON object from a model reply (tolerates ```json fences and leading prose)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:] if "\n" in t else t
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in response")
    return json.loads(t[start:end + 1])
