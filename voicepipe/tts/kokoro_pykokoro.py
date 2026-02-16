from __future__ import annotations

from dataclasses import replace
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KokoroOptions:
    voice: str = "af_sarah"
    speed: float = 1.0
    provider: str = "auto"  # auto|coreml|cpu (best-effort)


class KokoroTTS:
    def __init__(self, opts: KokoroOptions):
        self.opts = opts
        try:
            from pykokoro import build_pipeline, PipelineConfig, GenerationConfig  # type: ignore
            from pykokoro.tokenizer import TokenizerConfig  # type: ignore
            from pykokoro.stages.doc_parsers.ssmd import SsmdDocumentParser  # type: ignore
            from pykokoro.ssmd_parser import DEFAULT_PAUSE_NONE, DEFAULT_PAUSE_WEAK, parse_ssmd_to_segments  # type: ignore
            from pykokoro.stages.protocols import DocumentResult  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "pykokoro is not installed or failed to import. "
                "Try: `uv sync` and ensure `brew install espeak-ng` is installed."
            ) from e

        class _NoSpacySsmdParser(SsmdDocumentParser):  # type: ignore[misc]
            def parse(self, text: str, cfg: PipelineConfig, trace) -> DocumentResult:  # type: ignore[override]
                generation = cfg.generation
                initial_pause, segments = parse_ssmd_to_segments(
                    text,
                    lang=generation.lang,
                    pause_none=DEFAULT_PAUSE_NONE,
                    pause_weak=DEFAULT_PAUSE_WEAK,
                    pause_clause=generation.pause_clause,
                    pause_sentence=generation.pause_sentence,
                    pause_paragraph=generation.pause_paragraph,
                    use_spacy=False,
                )
                clean_text, spans, boundaries, doc_segments = self._build_document(  # type: ignore[attr-defined]
                    segments, initial_pause, trace
                )
                if generation.pause_mode == "auto":
                    boundaries.extend(self._sentence_boundaries(doc_segments, boundaries))  # type: ignore[attr-defined]
                return DocumentResult(
                    clean_text=clean_text,
                    annotation_spans=spans,
                    boundary_events=boundaries,
                    segments=doc_segments,
                )

        provider = None if opts.provider == "auto" else opts.provider
        self._GenerationConfig = GenerationConfig
        cfg = PipelineConfig(
            voice=opts.voice,
            generation=GenerationConfig(speed=float(opts.speed)),
            provider=provider,
            tokenizer_config=TokenizerConfig(use_spacy=False),
        )
        self._pipeline = build_pipeline(config=cfg, eager=False, doc_parser=_NoSpacySsmdParser())
        self._base_generation = self._pipeline.config.generation

    def synthesize(self, text: str, *, voice: str | None = None, speed: float | None = None) -> tuple[int, np.ndarray]:
        voice = voice or self.opts.voice
        speed = float(self.opts.speed if speed is None else speed)
        generation = replace(self._base_generation, speed=speed)
        res = self._pipeline.run(text, voice=voice, generation=generation)
        audio = res.audio
        sr = res.sample_rate

        audio_np = np.asarray(audio)
        if audio_np.dtype != np.float32:
            audio_np = audio_np.astype(np.float32, copy=False)
        audio_np = np.clip(audio_np, -1.0, 1.0)
        return int(sr), audio_np
