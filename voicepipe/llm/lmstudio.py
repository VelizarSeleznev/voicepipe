from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import httpx
import json


SYSTEM_PROMPT = (
    "User speaks Russian. Always respond in English. "
    "Keep it TTS-friendly: no markdown, short sentences. "
    "Return only the final answer text, without analysis or reasoning."
)


@dataclass(frozen=True)
class LmStudioOptions:
    base_url: str = "http://localhost:1234/v1"
    timeout_s: float = 60.0


class LmStudioClient:
    def __init__(self, opts: LmStudioOptions):
        self.base_url = opts.base_url.rstrip("/")
        self.timeout_s = opts.timeout_s

    def list_models(self) -> list[str]:
        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.get(f"{self.base_url}/models")
            r.raise_for_status()
            j = r.json()
            return [m.get("id", "") for m in j.get("data", []) if m.get("id")]

    def chat_stream(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            with client.stream("POST", f"{self.base_url}/chat/completions", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[len("data: ") :]
                    if line.strip() == "[DONE]":
                        break
                    try:
                        evt = json.loads(line)
                        delta = evt["choices"][0].get("delta", {}).get("content")
                        if delta:
                            yield str(delta)
                    except Exception:
                        continue

    def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.post(f"{self.base_url}/chat/completions", json=payload)
            r.raise_for_status()
            j = r.json()
            return (j["choices"][0]["message"].get("content") or "").strip()
