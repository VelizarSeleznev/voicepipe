from __future__ import annotations

from dataclasses import dataclass

from .voxtral_remote import VoxtralRemoteOptions, VoxtralRemoteSTT


@dataclass(frozen=True)
class VoxtralLocalOptions:
    model_id: str = "mistralai/Voxtral-Mini-4B-Realtime-2602"
    ws_url: str = "ws://127.0.0.1:8000/v1/realtime"
    timeout_s: float = 60.0


class VoxtralLocalSTT:
    """
    Local Voxtral path via a local vLLM Realtime server endpoint.
    """

    def __init__(self, opts: VoxtralLocalOptions):
        self.opts = opts
        self._remote = VoxtralRemoteSTT(
            VoxtralRemoteOptions(
                ws_url=opts.ws_url,
                timeout_s=opts.timeout_s,
            )
        )

    async def transcribe(self, wav_bytes: bytes, language: str | None) -> str:
        try:
            return await self._remote.transcribe(wav_bytes, language=language)
        except Exception as e:
            raise RuntimeError(
                "Voxtral local requires a running local vLLM Realtime server. "
                "Start vLLM with your Voxtral model and set WS URL (default: ws://127.0.0.1:8000/v1/realtime)."
            ) from e

