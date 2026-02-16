from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import tomllib


RecordingMode = Literal["vad", "manual"]
InputLang = Literal["ru", "en", "auto"]
SttBackend = Literal["whisper", "canary_local", "canary_remote", "voxtral_local", "voxtral_remote"]
KokoroProvider = Literal["auto", "coreml", "cpu"]


@dataclass(frozen=True)
class RecordingConfig:
    mode: RecordingMode = "vad"
    silence_to_stop_ms: int = 1600
    max_record_seconds: int = 25
    extra_wait_ms: int = 300
    dont_interrupt: bool = True
    think_pause_boost: bool = True
    think_pause_boost_ms: int = 1200


@dataclass(frozen=True)
class LangConfig:
    input: InputLang = "ru"
    output: Literal["en"] = "en"


@dataclass(frozen=True)
class WhisperConfig:
    model: str = "small"
    compute_type: str = "int8"


@dataclass(frozen=True)
class CanaryConfig:
    url: str = ""
    model_id: str = "nvidia/canary-qwen-2.5b"
    device: str = "auto"


@dataclass(frozen=True)
class VoxtralConfig:
    ws_url: str = ""
    model_id: str = "mistralai/Voxtral-Mini-4B-Realtime-2602"


@dataclass(frozen=True)
class SttConfig:
    backend: SttBackend = "whisper"
    whisper: WhisperConfig = WhisperConfig()
    canary: CanaryConfig = CanaryConfig()
    voxtral: VoxtralConfig = VoxtralConfig()


@dataclass(frozen=True)
class LlmConfig:
    base_url: str = "http://localhost:1234/v1"
    model: str = "qwen/qwen3-next-80b"
    temperature: float = 0.4
    max_tokens: int = 500
    timeout_s: float = 60.0


@dataclass(frozen=True)
class KokoroConfig:
    voice: str = "af_sarah"
    speed: float = 1.0
    provider: KokoroProvider = "auto"


@dataclass(frozen=True)
class TtsConfig:
    kokoro: KokoroConfig = KokoroConfig()


@dataclass(frozen=True)
class AppConfig:
    recording: RecordingConfig = RecordingConfig()
    lang: LangConfig = LangConfig()
    stt: SttConfig = SttConfig()
    llm: LlmConfig = LlmConfig()
    tts: TtsConfig = TtsConfig()


def default_config_path() -> Path:
    return Path.home() / ".config" / "voicepipe" / "config.toml"


def _get(d: dict[str, Any], key: str, default: Any) -> Any:
    val = d.get(key, default)
    return default if val is None else val


def load_config(path: Path | None = None) -> AppConfig:
    path = path or default_config_path()
    if not path.exists():
        return AppConfig()

    data = tomllib.loads(path.read_bytes().decode("utf-8"))
    recording = data.get("recording", {})
    lang = data.get("lang", {})
    stt = data.get("stt", {})
    whisper = stt.get("whisper", {})
    canary = stt.get("canary", {})
    voxtral = stt.get("voxtral", {})
    llm = data.get("llm", {})
    tts = data.get("tts", {})
    kokoro = tts.get("kokoro", {})

    return AppConfig(
        recording=RecordingConfig(
            mode=_get(recording, "mode", "vad"),
            silence_to_stop_ms=int(_get(recording, "silence_to_stop_ms", 1600)),
            max_record_seconds=int(_get(recording, "max_record_seconds", 25)),
            extra_wait_ms=int(_get(recording, "extra_wait_ms", 300)),
            dont_interrupt=bool(_get(recording, "dont_interrupt", True)),
            think_pause_boost=bool(_get(recording, "think_pause_boost", True)),
            think_pause_boost_ms=int(_get(recording, "think_pause_boost_ms", 1200)),
        ),
        lang=LangConfig(
            input=_get(lang, "input", "ru"),
            output="en",
        ),
        stt=SttConfig(
            backend=_get(stt, "backend", "whisper"),
            whisper=WhisperConfig(
                model=str(_get(whisper, "model", "small")),
                compute_type=str(_get(whisper, "compute_type", "int8")),
            ),
            canary=CanaryConfig(
                url=str(_get(canary, "url", "")),
                model_id=str(_get(canary, "model_id", "nvidia/canary-qwen-2.5b")),
                device=str(_get(canary, "device", "auto")),
            ),
            voxtral=VoxtralConfig(
                ws_url=str(_get(voxtral, "ws_url", "")),
                model_id=str(_get(voxtral, "model_id", "mistralai/Voxtral-Mini-4B-Realtime-2602")),
            ),
        ),
        llm=LlmConfig(
            base_url=str(_get(llm, "base_url", "http://localhost:1234/v1")),
            model=str(_get(llm, "model", "qwen/qwen3-next-80b")),
            temperature=float(_get(llm, "temperature", 0.4)),
            max_tokens=int(_get(llm, "max_tokens", 500)),
            timeout_s=float(_get(llm, "timeout_s", 60.0)),
        ),
        tts=TtsConfig(
            kokoro=KokoroConfig(
                voice=str(_get(kokoro, "voice", "af_sarah")),
                speed=float(_get(kokoro, "speed", 1.0)),
                provider=_get(kokoro, "provider", "auto"),
            )
        ),
    )


def _toml_quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    path = path or default_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    lines += ["[recording]"]
    lines += [f"mode = {_toml_quote(cfg.recording.mode)}"]
    lines += [f"silence_to_stop_ms = {int(cfg.recording.silence_to_stop_ms)}"]
    lines += [f"max_record_seconds = {int(cfg.recording.max_record_seconds)}"]
    lines += [f"extra_wait_ms = {int(cfg.recording.extra_wait_ms)}"]
    lines += [f"dont_interrupt = {'true' if cfg.recording.dont_interrupt else 'false'}"]
    lines += [f"think_pause_boost = {'true' if cfg.recording.think_pause_boost else 'false'}"]
    lines += [f"think_pause_boost_ms = {int(cfg.recording.think_pause_boost_ms)}"]
    lines += [""]

    lines += ["[lang]"]
    lines += [f"input = {_toml_quote(cfg.lang.input)}"]
    lines += [f"output = {_toml_quote('en')}"]
    lines += [""]

    lines += ["[stt]"]
    lines += [f"backend = {_toml_quote(cfg.stt.backend)}"]
    lines += [""]
    lines += ["[stt.whisper]"]
    lines += [f"model = {_toml_quote(cfg.stt.whisper.model)}"]
    lines += [f"compute_type = {_toml_quote(cfg.stt.whisper.compute_type)}"]
    lines += [""]
    lines += ["[stt.canary]"]
    lines += [f"url = {_toml_quote(cfg.stt.canary.url)}"]
    lines += [f"model_id = {_toml_quote(cfg.stt.canary.model_id)}"]
    lines += [f"device = {_toml_quote(cfg.stt.canary.device)}"]
    lines += [""]
    lines += ["[stt.voxtral]"]
    lines += [f"ws_url = {_toml_quote(cfg.stt.voxtral.ws_url)}"]
    lines += [f"model_id = {_toml_quote(cfg.stt.voxtral.model_id)}"]
    lines += [""]

    lines += ["[llm]"]
    lines += [f"base_url = {_toml_quote(cfg.llm.base_url)}"]
    lines += [f"model = {_toml_quote(cfg.llm.model)}"]
    lines += [f"temperature = {float(cfg.llm.temperature)}"]
    lines += [f"max_tokens = {int(cfg.llm.max_tokens)}"]
    lines += [f"timeout_s = {float(cfg.llm.timeout_s)}"]
    lines += [""]

    lines += ["[tts.kokoro]"]
    lines += [f"voice = {_toml_quote(cfg.tts.kokoro.voice)}"]
    lines += [f"speed = {float(cfg.tts.kokoro.speed)}"]
    lines += [f"provider = {_toml_quote(cfg.tts.kokoro.provider)}"]
    lines += [""]

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def with_overrides(cfg: AppConfig, **kwargs: Any) -> AppConfig:
    return replace(cfg, **kwargs)
