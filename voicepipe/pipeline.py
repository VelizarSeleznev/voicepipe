from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

from .config import AppConfig
from .llm.lmstudio import LmStudioClient, LmStudioOptions, SYSTEM_PROMPT
from .recording.vad_recorder import SAMPLE_RATE, VADRecorder, VadParams
from .stt.canary_local import CanaryLocalOptions, CanaryLocalSTT
from .stt.canary_remote import CanaryRemoteSTT
from .stt.voxtral_local import VoxtralLocalOptions, VoxtralLocalSTT
from .stt.voxtral_remote import VoxtralRemoteOptions, VoxtralRemoteSTT
from .stt.whisper_local import WhisperLocalSTT, WhisperOptions
from .text.sanitize import needs_more_ru, sanitize_for_tts
from .tts.kokoro_pykokoro import KokoroOptions, KokoroTTS


_WHISPER_CACHE: dict[tuple[str, str], WhisperLocalSTT] = {}
_CANARY_LOCAL_CACHE: dict[tuple[str, str], CanaryLocalSTT] = {}
_VOXTRAL_LOCAL_CACHE: dict[tuple[str, str, float], VoxtralLocalSTT] = {}
_LLM_CACHE: dict[tuple[str, float], LmStudioClient] = {}
_TTS_CACHE: dict[tuple[str], KokoroTTS] = {}


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    return audio.reshape(-1)


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    g = np.gcd(src_sr, dst_sr)
    up = dst_sr // g
    down = src_sr // g
    return resample_poly(audio, up, down).astype(np.float32, copy=False)


def normalize_audio_to_16k_f32(audio: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(audio)
    x = _to_mono(x)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    else:
        x = x.astype(np.float32, copy=False)
    x = np.clip(x, -1.0, 1.0)
    x = _resample(x, int(sr), SAMPLE_RATE)
    return x


def pcm16_to_wav_bytes(pcm16: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    pcm = np.asarray(pcm16).astype(np.int16, copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


@dataclass
class TurnResult:
    user_text: str
    assistant_text: str
    tts_text: str
    audio_sr: int
    audio: np.ndarray


class VoicePipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.recorder = VADRecorder()

        w_key = (cfg.stt.whisper.model, cfg.stt.whisper.compute_type)
        self.whisper = _WHISPER_CACHE.get(w_key) or WhisperLocalSTT(
            WhisperOptions(model=cfg.stt.whisper.model, compute_type=cfg.stt.whisper.compute_type)
        )
        _WHISPER_CACHE[w_key] = self.whisper
        c_key = (cfg.stt.canary.model_id, cfg.stt.canary.device)
        self.canary_local = _CANARY_LOCAL_CACHE.get(c_key) or CanaryLocalSTT(
            CanaryLocalOptions(
                model_id=cfg.stt.canary.model_id,
                device=cfg.stt.canary.device,
            )
        )
        _CANARY_LOCAL_CACHE[c_key] = self.canary_local

        v_key = (
            cfg.stt.voxtral.model_id,
            (cfg.stt.voxtral.ws_url or "ws://127.0.0.1:8000/v1/realtime"),
            float(cfg.llm.timeout_s),
        )
        self.voxtral_local = _VOXTRAL_LOCAL_CACHE.get(v_key) or VoxtralLocalSTT(
            VoxtralLocalOptions(
                model_id=cfg.stt.voxtral.model_id,
                ws_url=(cfg.stt.voxtral.ws_url or "ws://127.0.0.1:8000/v1/realtime"),
                timeout_s=cfg.llm.timeout_s,
            )
        )
        _VOXTRAL_LOCAL_CACHE[v_key] = self.voxtral_local

        l_key = (cfg.llm.base_url.rstrip("/"), float(cfg.llm.timeout_s))
        self.llm = _LLM_CACHE.get(l_key) or LmStudioClient(
            LmStudioOptions(base_url=cfg.llm.base_url, timeout_s=cfg.llm.timeout_s)
        )
        _LLM_CACHE[l_key] = self.llm

        t_key = (cfg.tts.kokoro.provider,)
        self.tts = _TTS_CACHE.get(t_key) or KokoroTTS(
            KokoroOptions(voice=cfg.tts.kokoro.voice, speed=cfg.tts.kokoro.speed, provider=cfg.tts.kokoro.provider)
        )
        _TTS_CACHE[t_key] = self.tts

    def record_with_vad(self, on_frame: Callable[[np.ndarray, bool], None] | None = None) -> np.ndarray:
        p = VadParams(
            silence_to_stop_ms=self.cfg.recording.silence_to_stop_ms,
            max_record_seconds=self.cfg.recording.max_record_seconds,
            extra_wait_ms=self.cfg.recording.extra_wait_ms,
            dont_interrupt=self.cfg.recording.dont_interrupt,
        )
        return self.recorder.record_utterance(p, on_frame=on_frame)

    def transcribe_local_whisper(self, pcm16: np.ndarray) -> str:
        audio_f32 = normalize_audio_to_16k_f32(pcm16, SAMPLE_RATE)
        lang = None if self.cfg.lang.input == "auto" else self.cfg.lang.input
        return self.whisper.transcribe(audio_f32, lang)

    def transcribe(self, pcm16: np.ndarray) -> str:
        backend = self.cfg.stt.backend
        if backend == "whisper":
            return self.transcribe_local_whisper(pcm16)

        wav_bytes = pcm16_to_wav_bytes(pcm16, SAMPLE_RATE)
        audio_f32 = normalize_audio_to_16k_f32(pcm16, SAMPLE_RATE)
        lang = None if self.cfg.lang.input == "auto" else self.cfg.lang.input

        if backend == "canary_local":
            return self.canary_local.transcribe(audio_f32, language=lang)

        if backend == "canary_remote":
            client = CanaryRemoteSTT(self.cfg.stt.canary.url, timeout_s=self.cfg.llm.timeout_s)
            return client.transcribe(wav_bytes, language=lang)

        if backend == "voxtral_local":
            import asyncio

            return asyncio.run(self.voxtral_local.transcribe(wav_bytes, language=lang))

        if backend == "voxtral_remote":
            opts = VoxtralRemoteOptions(ws_url=self.cfg.stt.voxtral.ws_url, timeout_s=self.cfg.llm.timeout_s)
            client = VoxtralRemoteSTT(opts)
            import asyncio

            return asyncio.run(client.transcribe(wav_bytes, language=lang))

        raise ValueError(f"Unknown STT backend: {backend}")

    def maybe_think_pause_boost(self, text1: str) -> tuple[str, np.ndarray | None]:
        if self.cfg.stt.backend != "whisper":
            return text1, None
        if not self.cfg.recording.think_pause_boost:
            return text1, None
        if not needs_more_ru(text1):
            return text1, None

        cont_params = VadParams(
            silence_to_stop_ms=self.cfg.recording.silence_to_stop_ms,
            max_record_seconds=self.cfg.recording.max_record_seconds,
            extra_wait_ms=self.cfg.recording.extra_wait_ms,
            dont_interrupt=self.cfg.recording.dont_interrupt,
        )
        cont_pcm = self.recorder.record_continuation(cont_params, self.cfg.recording.think_pause_boost_ms)
        if cont_pcm is None or cont_pcm.size == 0:
            return text1, None

        text2 = self.transcribe_local_whisper(cont_pcm)
        merged = (text1 + " " + text2).strip() if text2 else text1
        return merged, cont_pcm

    def llm_messages(self, history: list[tuple[str, str]], user_text: str) -> list[dict]:
        max_history_turns = 4
        msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, a in history[-max_history_turns:]:
            u_text = (u or "").strip()
            a_text = sanitize_for_tts(a)
            if u_text:
                msgs.append({"role": "user", "content": u_text})
            if a_text:
                msgs.append({"role": "assistant", "content": a_text})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def run_turn_blocking(self, history: list[tuple[str, str]], user_text: str) -> TurnResult:
        msgs = self.llm_messages(history, user_text)
        assistant_text = self.llm.chat(
            model=self.cfg.llm.model,
            messages=msgs,
            temperature=self.cfg.llm.temperature,
            max_tokens=self.cfg.llm.max_tokens,
        )
        assistant_text = sanitize_for_tts(assistant_text)
        tts_text = assistant_text
        sr, audio = self.tts.synthesize(
            tts_text,
            voice=self.cfg.tts.kokoro.voice,
            speed=self.cfg.tts.kokoro.speed,
        )
        return TurnResult(
            user_text=user_text,
            assistant_text=assistant_text,
            tts_text=tts_text,
            audio_sr=sr,
            audio=audio,
        )
