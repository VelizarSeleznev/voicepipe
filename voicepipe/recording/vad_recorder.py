from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import sounddevice as sd
from collections import deque

try:
    import webrtcvad  # type: ignore
except ModuleNotFoundError as e:  # pragma: no cover
    if getattr(e, "name", None) != "pkg_resources":
        raise
    import sys
    import types
    import importlib.metadata as metadata

    shim = types.ModuleType("pkg_resources")

    def _get_distribution(name: str):
        class _Dist:
            version: str

        d = _Dist()
        d.version = metadata.version(name)
        return d

    shim.get_distribution = _get_distribution  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = shim
    import webrtcvad  # type: ignore


SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 @ 16kHz


@dataclass(frozen=True)
class VadParams:
    silence_to_stop_ms: int = 1600
    max_record_seconds: int = 25
    extra_wait_ms: int = 300
    dont_interrupt: bool = True


class VadEndpointStateMachine:
    def __init__(self, params: VadParams):
        self.params = params
        self.speech_started = False
        self._voiced_run = 0
        self._silence_run = 0
        self._grace_remaining_frames: int | None = None

        self._speech_start_frames = int(np.ceil(180 / FRAME_MS))  # 6 frames @ 30ms
        self._silence_stop_frames = max(1, int(np.ceil(params.silence_to_stop_ms / FRAME_MS)))
        self._grace_frames = max(0, int(np.ceil(params.extra_wait_ms / FRAME_MS)))

    def step(self, is_voiced: bool) -> tuple[bool, bool]:
        """
        Consume one frame VAD result.
        Returns (should_stop, speech_started_now).
        """
        speech_started_now = False

        if not self.speech_started:
            self._voiced_run = self._voiced_run + 1 if is_voiced else 0
            if self._voiced_run >= self._speech_start_frames:
                self.speech_started = True
                speech_started_now = True
            return False, speech_started_now

        if self._grace_remaining_frames is not None:
            if is_voiced:
                self._grace_remaining_frames = None
                self._silence_run = 0
                return False, False
            self._grace_remaining_frames -= 1
            if self._grace_remaining_frames <= 0:
                return True, False
            return False, False

        if is_voiced:
            self._silence_run = 0
            return False, False

        self._silence_run += 1
        if self._silence_run >= self._silence_stop_frames:
            if self.params.dont_interrupt and self._grace_frames > 0:
                self._grace_remaining_frames = self._grace_frames
                return False, False
            return True, False

        return False, False


class VADRecorder:
    def __init__(self, aggressiveness: int = 2):
        self.vad = webrtcvad.Vad(aggressiveness)

    def _is_voiced_pcm16(self, pcm16: np.ndarray) -> bool:
        if pcm16.dtype != np.int16:
            raise TypeError("Expected int16 PCM for VAD")
        return self.vad.is_speech(pcm16.tobytes(), SAMPLE_RATE)

    def record_utterance(
        self,
        params: VadParams,
        on_frame: Callable[[np.ndarray, bool], None] | None = None,
    ) -> np.ndarray:
        max_frames = int(np.ceil(params.max_record_seconds * 1000 / FRAME_MS))
        sm = VadEndpointStateMachine(params)
        frames: list[np.ndarray] = []
        pre_roll = deque(maxlen=10)  # ~300ms @ 30ms frames

        with sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
        ) as stream:
            for _ in range(max_frames):
                block, _overflowed = stream.read(FRAME_SAMPLES)
                pcm16 = np.asarray(block).reshape(-1).astype(np.int16, copy=False)
                pre_roll.append(pcm16)
                voiced = self._is_voiced_pcm16(pcm16)
                if on_frame is not None:
                    try:
                        on_frame(pcm16, voiced)
                    except Exception:
                        pass
                should_stop, _speech_started_now = sm.step(voiced)
                if _speech_started_now:
                    frames.extend(list(pre_roll))
                    pre_roll.clear()
                elif sm.speech_started:
                    frames.append(pcm16)
                if should_stop:
                    if not params.dont_interrupt and params.extra_wait_ms > 0:
                        extra_frames = max(1, int(np.ceil(params.extra_wait_ms / FRAME_MS)))
                        for _ in range(extra_frames):
                            tail, _ = stream.read(FRAME_SAMPLES)
                            frames.append(np.asarray(tail).reshape(-1).astype(np.int16, copy=False))
                    break

        audio = np.concatenate(frames, axis=0) if frames else np.zeros((0,), dtype=np.int16)
        return audio

    def wait_for_speech_start(self, timeout_ms: int) -> bool:
        max_frames = int(np.ceil(timeout_ms / FRAME_MS))
        voiced_run = 0
        speech_start_frames = int(np.ceil(180 / FRAME_MS))

        with sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
        ) as stream:
            for _ in range(max_frames):
                block, _ = stream.read(FRAME_SAMPLES)
                pcm16 = np.asarray(block).reshape(-1).astype(np.int16, copy=False)
                voiced = self._is_voiced_pcm16(pcm16)
                voiced_run = voiced_run + 1 if voiced else 0
                if voiced_run >= speech_start_frames:
                    return True
        return False

    def record_continuation(self, params: VadParams, max_wait_ms: int) -> np.ndarray | None:
        """
        Wait up to max_wait_ms for speech start; if it starts, record a continuation utterance.
        """
        if max_wait_ms <= 0:
            return None

        started = self.wait_for_speech_start(max_wait_ms)
        if not started:
            return None

        return self.record_utterance(params)
