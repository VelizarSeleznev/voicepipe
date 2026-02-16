from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from faster_whisper import WhisperModel


@dataclass(frozen=True)
class WhisperOptions:
    model: str = "small"
    compute_type: str = "int8"


class WhisperLocalSTT:
    def __init__(self, opts: WhisperOptions):
        self.model = WhisperModel(opts.model, device="cpu", compute_type=opts.compute_type)

    def transcribe(self, audio_f32_16k: np.ndarray, language: str | None) -> str:
        segments, _info = self.model.transcribe(
            audio_f32_16k,
            language=language,
            vad_filter=True,
        )
        return " ".join((s.text or "").strip() for s in segments).strip()

