from __future__ import annotations
import re
import threading
import time
from typing import Any

import gradio as gr
import numpy as np

from .config import AppConfig, load_config, save_config
from .llm.lmstudio import LmStudioClient, LmStudioOptions, SYSTEM_PROMPT
from .pipeline import VoicePipeline, normalize_audio_to_16k_f32
from .text.sanitize import sanitize_for_tts


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        text_val = content.get("text")
        if isinstance(text_val, str):
            return text_val.strip()
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            txt = _content_to_text(item)
            if txt:
                parts.append(txt)
        return " ".join(parts).strip()
    return ""


def _chatbot_to_pairs(msgs: list[dict] | None) -> list[tuple[str, str]]:
    if not msgs:
        return []
    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None
    for m in msgs:
        if isinstance(m, (list, tuple)) and len(m) == 2:
            u = _content_to_text(m[0])
            a = _content_to_text(m[1])
            if u or a:
                pairs.append((u, a))
            continue
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = _content_to_text(m.get("content"))
        if role == "user":
            pending_user = content
        elif role == "assistant":
            if pending_user is None:
                continue
            pairs.append((pending_user, content))
            pending_user = None
    return pairs


def _append_turn(msgs: list[dict], user_text: str, assistant_text: str) -> list[dict]:
    return [*msgs, {"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}]


def _mic_badge_html(
    active: bool,
    detail: str = "",
    level_dbfs: float | None = None,
    voiced: bool | None = None,
    elapsed_s: float | None = None,
) -> str:
    color = "#c62828" if active else "#2e7d32"
    state = "ON" if active else "OFF"
    parts: list[str] = []
    if detail:
        parts.append(detail)
    if elapsed_s is not None and active:
        parts.append(f"{elapsed_s:.1f}s")
    if level_dbfs is not None:
        parts.append(f"{level_dbfs:.1f} dBFS")
    if voiced is not None:
        parts.append("voice" if voiced else "silence")
    suffix = f" | {' | '.join(parts)}" if parts else ""
    return (
        f"<div style='display:inline-block;padding:6px 10px;border-radius:10px;"
        f"background:{color};color:#fff;font-weight:700'>🎙 Mic: {state}{suffix}</div>"
    )


def _consume_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """
    Split streaming text into complete sentence chunks ready for incremental TTS.
    Returns (complete_chunks, remaining_partial).
    """
    if not buffer:
        return [], ""
    chunks: list[str] = []
    pos = 0
    pattern = re.compile(r"\s*(.+?[.!?…]+)(?=\s+|$)", re.DOTALL)
    while True:
        m = pattern.match(buffer, pos)
        if not m:
            break
        sentence = m.group(1).strip()
        if sentence:
            chunks.append(sentence)
        pos = m.end()
    return chunks, buffer[pos:]


def _default_input_device_name() -> str:
    try:
        import sounddevice as sd

        dev_idx = sd.default.device[0]
        if dev_idx is None or dev_idx < 0:
            return "no-default-input"
        dev = sd.query_devices(dev_idx)
        return str(dev.get("name", f"device-{dev_idx}"))
    except Exception:
        return "unavailable"


def _cfg_to_fields(cfg: AppConfig) -> dict[str, Any]:
    return {
        "recording_mode": "Auto-stop (VAD)" if cfg.recording.mode == "vad" else "Manual (fallback)",
        "silence_to_stop_ms": cfg.recording.silence_to_stop_ms,
        "max_record_seconds": cfg.recording.max_record_seconds,
        "extra_wait_ms": cfg.recording.extra_wait_ms,
        "dont_interrupt": cfg.recording.dont_interrupt,
        "think_pause_boost": cfg.recording.think_pause_boost,
        "think_pause_boost_ms": cfg.recording.think_pause_boost_ms,
        "input_lang": cfg.lang.input,
        "stt_backend": {
            "whisper": "Whisper (local)",
            "canary_local": "Canary-Qwen (local)",
            "canary_remote": "Canary-Qwen (remote, EN-only)",
            "voxtral_local": "Voxtral Mini Realtime (local)",
            "voxtral_remote": "Voxtral Mini Realtime (remote)",
        }.get(cfg.stt.backend, "Whisper (local)"),
        "lmstudio_base_url": cfg.llm.base_url,
        "llm_model": cfg.llm.model,
        "temperature": cfg.llm.temperature,
        "max_tokens": cfg.llm.max_tokens,
        "timeout_s": cfg.llm.timeout_s,
        "canary_url": cfg.stt.canary.url,
        "canary_model_id": cfg.stt.canary.model_id,
        "canary_device": cfg.stt.canary.device,
        "voxtral_ws_url": cfg.stt.voxtral.ws_url,
        "voxtral_model_id": cfg.stt.voxtral.model_id,
        "kokoro_voice": cfg.tts.kokoro.voice,
        "kokoro_speed": cfg.tts.kokoro.speed,
    }


def _audio_from_gradio(audio_tuple: Any) -> tuple[int, np.ndarray] | None:
    if audio_tuple is None:
        return None
    if isinstance(audio_tuple, (tuple, list)) and len(audio_tuple) == 2:
        sr, data = audio_tuple
        return int(sr), np.asarray(data)
    return None


def build_app():
    cfg = load_config()
    defaults = _cfg_to_fields(cfg)
    try:  # best-effort; app can still start without pykokoro installed
        from pykokoro.onnx_backend import VOICE_NAMES_V1_0  # type: ignore

        voice_choices = list(VOICE_NAMES_V1_0)
    except Exception:
        voice_choices = [defaults["kokoro_voice"]] if defaults["kokoro_voice"] else []

    with gr.Blocks(title="voicepipe") as demo:
        gr.Markdown(
            "## voicepipe — STT (RU) → LM Studio LLM → Kokoro TTS (EN)\n"
            "- Default: Auto-stop (VAD) recording (no hold-to-talk)\n"
            "- Assistant always replies in English (TTS-friendly)\n"
        )

        with gr.Row():
            recording_mode = gr.Dropdown(
                ["Auto-stop (VAD)", "Manual (fallback)"],
                value=defaults["recording_mode"],
                label="Recording mode",
            )
            stt_backend = gr.Dropdown(
                [
                    "Whisper (local)",
                    "Canary-Qwen (local)",
                    "Canary-Qwen (remote, EN-only)",
                    "Voxtral Mini Realtime (local)",
                    "Voxtral Mini Realtime (remote)",
                ],
                value=defaults["stt_backend"],
                label="STT backend",
            )
            input_lang = gr.Dropdown(
                ["ru", "auto", "en"],
                value=defaults["input_lang"],
                label="Input speech lang",
            )

        with gr.Accordion("VAD params (Auto-stop)", open=True) as vad_panel:
            with gr.Row():
                silence_to_stop_ms = gr.Number(
                    value=defaults["silence_to_stop_ms"], label="silence_to_stop_ms", precision=0
                )
                max_record_seconds = gr.Number(
                    value=defaults["max_record_seconds"], label="max_record_seconds", precision=0
                )
                extra_wait_ms = gr.Number(
                    value=defaults["extra_wait_ms"], label="extra_wait_ms", precision=0
                )
            with gr.Row():
                dont_interrupt = gr.Checkbox(value=defaults["dont_interrupt"], label="dont_interrupt")
                think_pause_boost = gr.Checkbox(
                    value=defaults["think_pause_boost"], label="think_pause_boost"
                )
                think_pause_boost_ms = gr.Number(
                    value=defaults["think_pause_boost_ms"], label="think_pause_boost_ms", precision=0
                )

        with gr.Accordion("Settings", open=False):
            with gr.Row():
                lmstudio_base_url = gr.Textbox(
                    value=defaults["lmstudio_base_url"], label="LM Studio base_url"
                )
                timeout_s = gr.Number(value=defaults["timeout_s"], label="timeout_s", precision=2)
            with gr.Row():
                canary_url = gr.Textbox(value=defaults["canary_url"], label="Canary remote URL")
                voxtral_ws_url = gr.Textbox(value=defaults["voxtral_ws_url"], label="Voxtral WS URL")
            with gr.Row():
                canary_model_id = gr.Textbox(value=defaults["canary_model_id"], label="Canary local model_id")
                voxtral_model_id = gr.Textbox(value=defaults["voxtral_model_id"], label="Voxtral local model_id")
            with gr.Row():
                canary_device = gr.Dropdown(
                    ["auto", "cpu", "cuda"],
                    value=defaults["canary_device"],
                    label="Canary local device",
                )
            with gr.Row():
                temperature = gr.Slider(
                    0.0, 2.0, value=defaults["temperature"], step=0.05, label="temperature"
                )
                max_tokens = gr.Slider(32, 2048, value=defaults["max_tokens"], step=1, label="max_tokens")

        with gr.Row():
            llm_model = gr.Dropdown(
                choices=[defaults["llm_model"]] if defaults["llm_model"] else [],
                value=defaults["llm_model"],
                label="LLM model",
                allow_custom_value=True,
            )
            refresh_models = gr.Button("Refresh models")

        with gr.Row():
            kokoro_voice = gr.Dropdown(
                choices=voice_choices,
                value=defaults["kokoro_voice"],
                label="Kokoro voice (EN)",
                allow_custom_value=True,
            )
            kokoro_speed = gr.Slider(0.5, 1.5, value=defaults["kokoro_speed"], step=0.05, label="speed")

        status = gr.Markdown("Ready.")
        mic_status = gr.HTML(_mic_badge_html(False, "idle"))
        chatbot = gr.Chatbot(label="Chat")
        history_state = gr.State([])
        audio_out = gr.Audio(label="Assistant audio", autoplay=True)

        with gr.Row():
            start_turn = gr.Button("Start voice turn", variant="primary")
            clear_chat = gr.Button("Clear chat")

        with gr.Accordion("Manual audio (fallback)", open=False) as manual_panel:
            manual_audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Record audio (manual)")
            send_manual = gr.Button("Send manual audio")

        autoplay_js = """
        (...args) => {
            try {
                const kick = () => {
                    document.querySelectorAll("audio").forEach((el) => {
                        el.autoplay = true;
                        const p = el.play();
                        if (p && typeof p.catch === "function") p.catch(() => {});
                    });
                };
                kick();
                if (!window.__voicepipe_autoplay_timer) {
                    window.__voicepipe_autoplay_timer = setInterval(kick, 300);
                    setTimeout(() => {
                        if (window.__voicepipe_autoplay_timer) {
                            clearInterval(window.__voicepipe_autoplay_timer);
                            window.__voicepipe_autoplay_timer = null;
                        }
                    }, 120000);
                }
            } catch (_) {}
            return args;
        }
        """

        def _panel_visibility(mode: str):
            is_vad = mode.startswith("Auto")
            return gr.update(visible=is_vad), gr.update(visible=not is_vad)

        recording_mode.change(_panel_visibility, inputs=[recording_mode], outputs=[vad_panel, manual_panel])

        def _refresh_models(base_url: str, timeout: float):
            try:
                client = LmStudioClient(LmStudioOptions(base_url=base_url, timeout_s=timeout))
                models = client.list_models()
                return gr.update(choices=models, value=(models[0] if models else "")), "Models refreshed."
            except Exception as e:
                return gr.update(choices=[], value=""), f"Failed to list models: {e}"

        refresh_models.click(_refresh_models, inputs=[lmstudio_base_url, timeout_s], outputs=[llm_model, status])

        def _clear():
            return [], [], "Cleared.", None, _mic_badge_html(False, "idle")

        clear_chat.click(_clear, outputs=[chatbot, history_state, status, audio_out, mic_status])

        def _validate(
            _recording_mode: str,
            _stt_backend: str,
            _input_lang: str,
            _lmstudio_base_url: str,
            _llm_model: str,
            _canary_url: str,
            _voxtral_ws_url: str,
            _canary_model_id: str,
            _voxtral_model_id: str,
        ) -> str | None:
            if _stt_backend.startswith("Canary-Qwen (remote") and _input_lang == "ru":
                return "Canary-Qwen is marked EN-only. Choose Whisper for Russian input."
            if _stt_backend.startswith("Canary-Qwen (remote") and not (_canary_url or "").strip():
                return "Canary remote URL is empty. Set it in Settings."
            if _stt_backend.startswith("Voxtral Mini Realtime (remote") and not (_voxtral_ws_url or "").strip():
                return "Voxtral WS URL is empty. Set it in Settings."
            if _stt_backend.startswith("Canary-Qwen (local") and not (_canary_model_id or "").strip():
                return "Canary local model_id is empty. Set it in Settings."
            if _stt_backend.startswith("Voxtral Mini Realtime (local") and not (_voxtral_model_id or "").strip():
                return "Voxtral local model_id is empty. Set it in Settings."
            if not (_lmstudio_base_url or "").strip():
                return "LM Studio base_url is empty."
            if not (_llm_model or "").strip():
                return "LLM model is empty. Click Refresh models."
            return None

        def _to_cfg(
            _recording_mode: str,
            _silence_to_stop_ms: float,
            _max_record_seconds: float,
            _extra_wait_ms: float,
            _dont_interrupt: bool,
            _think_pause_boost: bool,
            _think_pause_boost_ms: float,
            _input_lang: str,
            _stt_backend: str,
            _lmstudio_base_url: str,
            _llm_model: str,
            _temperature: float,
            _max_tokens: int,
            _timeout_s: float,
            _canary_url: str,
            _voxtral_ws_url: str,
            _canary_model_id: str,
            _canary_device: str,
            _voxtral_model_id: str,
            _kokoro_voice: str,
            _kokoro_speed: float,
        ) -> AppConfig:
            mode = "vad" if _recording_mode.startswith("Auto") else "manual"
            stt_backend_map = {
                "Whisper (local)": "whisper",
                "Canary-Qwen (local)": "canary_local",
                "Canary-Qwen (remote, EN-only)": "canary_remote",
                "Voxtral Mini Realtime (local)": "voxtral_local",
                "Voxtral Mini Realtime (remote)": "voxtral_remote",
            }
            backend = stt_backend_map.get(_stt_backend, "whisper")
            return AppConfig(
                recording=cfg.recording.__class__(
                    mode=mode,
                    silence_to_stop_ms=int(_silence_to_stop_ms),
                    max_record_seconds=int(_max_record_seconds),
                    extra_wait_ms=int(_extra_wait_ms),
                    dont_interrupt=bool(_dont_interrupt),
                    think_pause_boost=bool(_think_pause_boost),
                    think_pause_boost_ms=int(_think_pause_boost_ms),
                ),
                lang=cfg.lang.__class__(input=_input_lang, output="en"),
                stt=cfg.stt.__class__(
                    backend=backend,
                    whisper=cfg.stt.whisper,
                    canary=cfg.stt.canary.__class__(
                        url=str(_canary_url or ""),
                        model_id=str(_canary_model_id or ""),
                        device=str(_canary_device or "auto"),
                    ),
                    voxtral=cfg.stt.voxtral.__class__(
                        ws_url=str(_voxtral_ws_url or ""),
                        model_id=str(_voxtral_model_id or ""),
                    ),
                ),
                llm=cfg.llm.__class__(
                    base_url=str(_lmstudio_base_url),
                    model=str(_llm_model),
                    temperature=float(_temperature),
                    max_tokens=int(_max_tokens),
                    timeout_s=float(_timeout_s),
                ),
                tts=cfg.tts.__class__(
                    kokoro=cfg.tts.kokoro.__class__(
                        voice=str(_kokoro_voice),
                        speed=float(_kokoro_speed),
                        provider=cfg.tts.kokoro.provider,
                    )
                ),
            )

        def _run_voice_turn(
            history_messages: list[dict] | None,
            _recording_mode: str,
            _stt_backend: str,
            _input_lang: str,
            _silence_to_stop_ms: float,
            _max_record_seconds: float,
            _extra_wait_ms: float,
            _dont_interrupt: bool,
            _think_pause_boost: bool,
            _think_pause_boost_ms: float,
            _lmstudio_base_url: str,
            _llm_model: str,
            _temperature: float,
            _max_tokens: int,
            _timeout_s: float,
            _canary_url: str,
            _voxtral_ws_url: str,
            _canary_model_id: str,
            _canary_device: str,
            _voxtral_model_id: str,
            _kokoro_voice: str,
            _kokoro_speed: float,
        ):
            messages = history_messages or []
            history = _chatbot_to_pairs(messages)
            def _emit(msgs: list[dict], st: str, aud: Any, mic: str):
                return msgs, msgs, st, aud, mic
            err = _validate(
                _recording_mode,
                _stt_backend,
                _input_lang,
                _lmstudio_base_url,
                _llm_model,
                _canary_url,
                _voxtral_ws_url,
                _canary_model_id,
                _voxtral_model_id,
            )
            if err:
                yield _emit(messages, f"Error: {err}", None, _mic_badge_html(False, "error"))
                return

            if not _recording_mode.startswith("Auto"):
                yield _emit(
                    messages,
                    "Manual mode: record audio in the 'Manual audio (fallback)' section and click 'Send manual audio'.",
                    None,
                    _mic_badge_html(False, "manual mode"),
                )
                return

            cfg1 = _to_cfg(
                _recording_mode,
                _silence_to_stop_ms,
                _max_record_seconds,
                _extra_wait_ms,
                _dont_interrupt,
                _think_pause_boost,
                _think_pause_boost_ms,
                _input_lang,
                _stt_backend,
                _lmstudio_base_url,
                _llm_model,
                _temperature,
                _max_tokens,
                _timeout_s,
                _canary_url,
                _voxtral_ws_url,
                _canary_model_id,
                _canary_device,
                _voxtral_model_id,
                _kokoro_voice,
                _kokoro_speed,
            )
            save_config(cfg1)
            pipe = VoicePipeline(cfg1)

            mic_name = _default_input_device_name()
            yield _emit(messages, "Listening… (auto-stop on silence)", None, _mic_badge_html(True, mic_name, elapsed_s=0.0))
            try:
                rec_result: dict[str, Any] = {}
                rec_error: dict[str, Exception] = {}
                rec_state = {
                    "dbfs": -120.0,
                    "voiced": False,
                }
                rec_start = time.monotonic()

                def _on_frame(frame_pcm16: np.ndarray, voiced: bool) -> None:
                    rms = float(np.sqrt(np.mean((frame_pcm16.astype(np.float32) / 32768.0) ** 2)))
                    rec_state["dbfs"] = 20.0 * np.log10(max(rms, 1e-7))
                    rec_state["voiced"] = bool(voiced)

                def _record_worker() -> None:
                    try:
                        rec_result["pcm16"] = pipe.record_with_vad(on_frame=_on_frame)
                    except Exception as e:
                        rec_error["error"] = e

                record_thread = threading.Thread(target=_record_worker, daemon=True)
                record_thread.start()
                while record_thread.is_alive():
                    elapsed = time.monotonic() - rec_start
                    yield _emit(
                        messages,
                        "Listening… (auto-stop on silence)",
                        gr.skip(),
                        _mic_badge_html(
                            True,
                            mic_name,
                            level_dbfs=float(rec_state["dbfs"]),
                            voiced=bool(rec_state["voiced"]),
                            elapsed_s=elapsed,
                        ),
                    )
                    time.sleep(0.2)
                record_thread.join()
                if "error" in rec_error:
                    raise rec_error["error"]

                pcm16 = rec_result.get("pcm16")
                if pcm16 is None:
                    raise RuntimeError("Recording failed: no audio buffer returned.")
                if pcm16.size == 0:
                    yield _emit(messages, "No audio captured.", None, _mic_badge_html(False, "no audio"))
                    return

                duration_s = float(pcm16.shape[0]) / 16000.0
                rms = float(np.sqrt(np.mean((pcm16.astype(np.float32) / 32768.0) ** 2)))
                dbfs = 20.0 * np.log10(max(rms, 1e-7))
                user_text1 = pipe.transcribe(pcm16)
                user_text, cont_pcm = pipe.maybe_think_pause_boost(user_text1)
                if not user_text:
                    yield _emit(
                        messages,
                        "STT produced empty text.",
                        None,
                        _mic_badge_html(False, f"{duration_s:.1f}s, {dbfs:.1f} dBFS"),
                    )
                    return

                updated_msgs = _append_turn(messages, user_text, "")
                yield _emit(
                    updated_msgs,
                    f"Thinking… (LM Studio) | captured {duration_s:.1f}s, {dbfs:.1f} dBFS",
                    None,
                    _mic_badge_html(False, f"{duration_s:.1f}s"),
                )

                # LLM streaming -> update last assistant text progressively
                msgs = pipe.llm_messages(history, user_text)
                assistant_acc = ""
                tts_pending = ""
                audio_emitted = False
                queued_tts_chunks: list[tuple[int, np.ndarray, float]] = []
                next_audio_emit_at = 0.0
                min_first_chunk_s = 0.9
                min_next_chunk_s = 0.6
                min_gap_s = 0.25
                first_chunk_played = False
                batch_sr: int | None = None
                batch_parts: list[np.ndarray] = []
                batch_dur_s = 0.0

                def _enqueue_tts_chunk(sr: int, audio: np.ndarray) -> None:
                    nonlocal batch_sr, batch_dur_s
                    chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
                    if chunk.size == 0:
                        return
                    duration_s = float(chunk.shape[0]) / float(sr)
                    if batch_sr is None:
                        batch_sr = int(sr)
                    elif batch_sr != int(sr):
                        raise RuntimeError(f"TTS sample rate changed from {batch_sr} to {sr}")
                    batch_parts.append(chunk)
                    batch_dur_s += duration_s

                def _flush_tts_batch(force: bool = False) -> None:
                    nonlocal batch_sr, batch_parts, batch_dur_s
                    if batch_sr is None or not batch_parts:
                        return
                    threshold = min_next_chunk_s if first_chunk_played else min_first_chunk_s
                    if (not force) and batch_dur_s < threshold:
                        return
                    merged = np.concatenate(batch_parts, axis=0)
                    queued_tts_chunks.append((batch_sr, merged, batch_dur_s))
                    batch_sr = None
                    batch_parts = []
                    batch_dur_s = 0.0
                updated_msgs = _append_turn(messages, user_text, assistant_acc)
                stream_error: Exception | None = None
                try:
                    for delta in pipe.llm.chat_stream(
                        model=cfg1.llm.model,
                        messages=msgs,
                        temperature=cfg1.llm.temperature,
                        max_tokens=cfg1.llm.max_tokens,
                    ):
                        assistant_acc += delta
                        tts_pending += delta
                        ready_sentences, tts_pending = _consume_complete_sentences(tts_pending)
                        for sentence in ready_sentences:
                            tts_chunk_text = sanitize_for_tts(sentence)
                            if not tts_chunk_text:
                                continue
                            chunk_sr, chunk_audio = pipe.tts.synthesize(
                                tts_chunk_text,
                                voice=cfg1.tts.kokoro.voice,
                                speed=cfg1.tts.kokoro.speed,
                            )
                            _enqueue_tts_chunk(chunk_sr, chunk_audio)
                            _flush_tts_batch(force=False)
                            updated_msgs = _append_turn(messages, user_text, assistant_acc)

                        updated_msgs = _append_turn(messages, user_text, assistant_acc)
                        now = time.monotonic()
                        if queued_tts_chunks and now >= next_audio_emit_at:
                            out_sr, out_audio, out_dur = queued_tts_chunks.pop(0)
                            next_audio_emit_at = now + max(min_gap_s, out_dur - 0.05)
                            audio_emitted = True
                            first_chunk_played = True
                            yield _emit(updated_msgs, "Speaking… (parallel TTS)", (out_sr, out_audio), _mic_badge_html(False, "idle"))
                        elif len(assistant_acc) % 40 < len(delta):  # small throttle
                            yield _emit(updated_msgs, "Thinking… (LLM stream)", gr.skip(), _mic_badge_html(False, "idle"))
                except Exception as stream_exc:
                    stream_error = stream_exc

                assistant_text = sanitize_for_tts(assistant_acc)
                if stream_error and not assistant_text:
                    yield _emit(
                        updated_msgs,
                        "LLM stream failed, retrying in non-stream mode…",
                        gr.skip(),
                        _mic_badge_html(False, "idle"),
                    )
                    fallback_msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                    ]
                    assistant_text = sanitize_for_tts(
                        pipe.llm.chat(
                            model=cfg1.llm.model,
                            messages=fallback_msgs,
                            temperature=cfg1.llm.temperature,
                            max_tokens=cfg1.llm.max_tokens,
                        )
                    )
                if not assistant_text:
                    yield _emit(
                        _append_turn(messages, user_text, ""),
                        "LLM returned empty response.",
                        None,
                        _mic_badge_html(False, "idle"),
                    )
                    return

                final_msgs = _append_turn(messages, user_text, assistant_text)
                tail_text = sanitize_for_tts(tts_pending)
                if tail_text:
                    tail_sr, tail_audio = pipe.tts.synthesize(
                        tail_text,
                        voice=cfg1.tts.kokoro.voice,
                        speed=cfg1.tts.kokoro.speed,
                    )
                    _enqueue_tts_chunk(tail_sr, tail_audio)
                _flush_tts_batch(force=True)

                if not audio_emitted and not queued_tts_chunks:
                    tts_text = sanitize_for_tts(assistant_text)
                    fallback_sr, fallback_audio = pipe.tts.synthesize(
                        tts_text,
                        voice=cfg1.tts.kokoro.voice,
                        speed=cfg1.tts.kokoro.speed,
                    )
                    _enqueue_tts_chunk(fallback_sr, fallback_audio)
                    _flush_tts_batch(force=True)

                final_audio = gr.skip()
                while queued_tts_chunks:
                    now = time.monotonic()
                    if now < next_audio_emit_at:
                        time.sleep(min(0.1, next_audio_emit_at - now))
                        continue
                    out_sr, out_audio, out_dur = queued_tts_chunks.pop(0)
                    next_audio_emit_at = time.monotonic() + max(min_gap_s, out_dur - 0.05)
                    audio_emitted = True
                    first_chunk_played = True
                    final_audio = (out_sr, out_audio)
                    yield _emit(final_msgs, "Speaking… (parallel TTS)", final_audio, _mic_badge_html(False, "idle"))
                if not audio_emitted:
                    final_audio = None
                yield _emit(final_msgs, "Done.", final_audio, _mic_badge_html(False, "idle"))
            except Exception as e:
                yield _emit(messages, f"Error: {e}", None, _mic_badge_html(False, "error"))

        start_turn.click(
            _run_voice_turn,
            inputs=[
                history_state,
                recording_mode,
                stt_backend,
                input_lang,
                silence_to_stop_ms,
                max_record_seconds,
                extra_wait_ms,
                dont_interrupt,
                think_pause_boost,
                think_pause_boost_ms,
                lmstudio_base_url,
                llm_model,
                temperature,
                max_tokens,
                timeout_s,
                canary_url,
                voxtral_ws_url,
                canary_model_id,
                canary_device,
                voxtral_model_id,
                kokoro_voice,
                kokoro_speed,
            ],
            outputs=[chatbot, history_state, status, audio_out, mic_status],
            js=autoplay_js,
        )

        def _send_manual_turn(
            audio_np: Any,
            history_messages: list[dict] | None,
            _recording_mode: str,
            _stt_backend: str,
            _input_lang: str,
            _silence_to_stop_ms: float,
            _max_record_seconds: float,
            _extra_wait_ms: float,
            _dont_interrupt: bool,
            _think_pause_boost: bool,
            _think_pause_boost_ms: float,
            _lmstudio_base_url: str,
            _llm_model: str,
            _temperature: float,
            _max_tokens: int,
            _timeout_s: float,
            _canary_url: str,
            _voxtral_ws_url: str,
            _canary_model_id: str,
            _canary_device: str,
            _voxtral_model_id: str,
            _kokoro_voice: str,
            _kokoro_speed: float,
        ):
            messages = history_messages or []
            history = _chatbot_to_pairs(messages)
            def _emit(msgs: list[dict], st: str, aud: Any, mic: str):
                return msgs, msgs, st, aud, mic
            err = _validate(
                _recording_mode,
                _stt_backend,
                _input_lang,
                _lmstudio_base_url,
                _llm_model,
                _canary_url,
                _voxtral_ws_url,
                _canary_model_id,
                _voxtral_model_id,
            )
            if err:
                return _emit(messages, f"Error: {err}", None, _mic_badge_html(False, "error"))

            cfg1 = _to_cfg(
                _recording_mode,
                _silence_to_stop_ms,
                _max_record_seconds,
                _extra_wait_ms,
                _dont_interrupt,
                _think_pause_boost,
                _think_pause_boost_ms,
                _input_lang,
                _stt_backend,
                _lmstudio_base_url,
                _llm_model,
                _temperature,
                _max_tokens,
                _timeout_s,
                _canary_url,
                _voxtral_ws_url,
                _canary_model_id,
                _canary_device,
                _voxtral_model_id,
                _kokoro_voice,
                _kokoro_speed,
            )
            save_config(cfg1)
            pipe = VoicePipeline(cfg1)

            aud = _audio_from_gradio(audio_np)
            if aud is None:
                return _emit(messages, "No manual audio provided.", None, _mic_badge_html(False, "manual no audio"))
            sr_in, data = aud
            data = np.asarray(data)
            data_mono = data.mean(axis=1) if data.ndim == 2 else data
            audio16k = normalize_audio_to_16k_f32(data_mono, int(sr_in))
            pcm16 = (np.clip(audio16k, -1.0, 1.0) * 32767.0).astype(np.int16)
            duration_s = float(pcm16.shape[0]) / 16000.0
            rms = float(np.sqrt(np.mean((pcm16.astype(np.float32) / 32768.0) ** 2)))
            dbfs = 20.0 * np.log10(max(rms, 1e-7))
            user_text = pipe.transcribe(pcm16)
            if not user_text:
                return _emit(
                    messages,
                    "STT produced empty text.",
                    None,
                    _mic_badge_html(False, f"manual {duration_s:.1f}s"),
                )

            res = pipe.run_turn_blocking(history, user_text)
            final_msgs = _append_turn(messages, res.user_text, res.assistant_text)
            return _emit(
                final_msgs,
                f"Done. (manual audio {duration_s:.1f}s, {dbfs:.1f} dBFS)",
                (res.audio_sr, res.audio),
                _mic_badge_html(False, "manual complete"),
            )

        send_manual.click(
            _send_manual_turn,
            inputs=[
                manual_audio,
                history_state,
                recording_mode,
                stt_backend,
                input_lang,
                silence_to_stop_ms,
                max_record_seconds,
                extra_wait_ms,
                dont_interrupt,
                think_pause_boost,
                think_pause_boost_ms,
                lmstudio_base_url,
                llm_model,
                temperature,
                max_tokens,
                timeout_s,
                canary_url,
                voxtral_ws_url,
                canary_model_id,
                canary_device,
                voxtral_model_id,
                kokoro_voice,
                kokoro_speed,
            ],
            outputs=[chatbot, history_state, status, audio_out, mic_status],
            js=autoplay_js,
        )

        demo.load(_panel_visibility, inputs=[recording_mode], outputs=[vad_panel, manual_panel])

    return demo


def main():
    demo = build_app()
    demo.queue(default_concurrency_limit=1)
    demo.launch(show_error=True)


if __name__ == "__main__":
    main()
