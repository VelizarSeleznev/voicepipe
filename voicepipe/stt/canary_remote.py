from __future__ import annotations

import io

import httpx
import numpy as np


class CanaryRemoteSTT:
    """
    Simple HTTP client for a user-provided Canary-Qwen STT service.

    Contract:
      POST {url}/transcribe (multipart: file=@audio.wav, language=en|auto)
      -> { "text": "...", "segments": [...] }
    """

    def __init__(self, base_url: str, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def transcribe(self, wav_bytes: bytes, language: str | None) -> str:
        if not self.base_url:
            raise ValueError("Canary remote URL is empty. Set it in Settings.")

        lang = language or "auto"
        with httpx.Client(timeout=self.timeout_s) as client:
            files = {"file": ("audio.wav", io.BytesIO(wav_bytes), "audio/wav")}
            data = {"language": lang}
            r = client.post(f"{self.base_url}/transcribe", files=files, data=data)
            r.raise_for_status()
            j = r.json()
            return (j.get("text") or "").strip()

