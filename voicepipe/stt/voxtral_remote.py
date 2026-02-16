from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import numpy as np
import websockets


@dataclass(frozen=True)
class VoxtralRemoteOptions:
    ws_url: str
    timeout_s: float = 60.0


class VoxtralRemoteSTT:
    """
    Minimal client for an OpenAI-Realtime-style WS endpoint (e.g., vLLM Realtime).

    This is intentionally conservative: for MVP we only try to get a final transcript.
    Servers differ; if your endpoint expects a different schema, adjust this file.
    """

    def __init__(self, opts: VoxtralRemoteOptions):
        self.opts = opts

    async def transcribe(self, wav_bytes: bytes, language: str | None) -> str:
        if not self.opts.ws_url:
            raise ValueError("Voxtral ws_url is empty. Set it in Settings.")

        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        lang = language or "auto"

        async with websockets.connect(self.opts.ws_url, open_timeout=self.opts.timeout_s) as ws:
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await ws.send(
                json.dumps(
                    {
                        "type": "response.create",
                        "response": {
                            "modalities": ["text"],
                            "instructions": f"Transcribe the user's speech. Language hint: {lang}. Return only the transcript.",
                        },
                    }
                )
            )

            transcript_parts: list[str] = []
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue

                t = msg.get("type")
                if t in ("response.output_text.delta", "transcription.delta"):
                    delta = msg.get("delta") or ""
                    transcript_parts.append(str(delta))
                if t in ("response.output_text.done", "response.completed", "transcription.done"):
                    break
                if t == "error":
                    raise RuntimeError(msg.get("error", {}).get("message", "Voxtral realtime error"))

            return "".join(transcript_parts).strip()

