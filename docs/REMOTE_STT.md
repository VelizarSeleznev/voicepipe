# Remote STT backends (Canary / Voxtral)

This project is designed to run fully local on macOS using **Whisper (local)**.

`Canary-Qwen` and `Voxtral Mini Realtime` generally require an NVIDIA GPU stack.

- `Canary local` in this app expects NVIDIA NeMo SpeechLM2 runtime.
- `Voxtral local` in this app expects a local vLLM Realtime WS endpoint.

## Canary-Qwen (remote, EN-only)

Expected service contract:

- `POST /transcribe`
  - multipart field `file=@audio.wav`
  - optional form field `language=en|auto`
- response JSON:
  - `{ "text": "...", "segments": [...] }`

Configure in UI Settings: `Canary remote URL`.

## Voxtral Mini Realtime (remote, WS)

The current client in `voicepipe/stt/voxtral_remote.py` assumes an **OpenAI-Realtime-style** WebSocket API (e.g., vLLM Realtime-compatible):

- connect to `ws://host:port/v1/realtime`
- send `input_audio_buffer.append`, `commit`, `response.create`
- read text deltas until done

Configure in UI Settings: `Voxtral WS URL`.

If your server uses a different protocol, adjust `voicepipe/stt/voxtral_remote.py`.
