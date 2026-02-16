# voicepipe

Minimal local voice chat UI on macOS (Gradio): **STT (RU) → LM Studio LLM → Kokoro TTS (EN)**, with **VAD auto-stop** recording (no hold-to-talk) and a manual fallback.

## Prereqs (macOS)

- LM Studio running an OpenAI-compatible server on `http://localhost:1234/v1`
- Homebrew deps:
  - `brew install portaudio espeak-ng`

## Setup

```bash
cd /Users/velizard/Projects/voicepipe
uv venv
uv sync
```

## Run

```bash
uv run python -m voicepipe.app
```

Open the printed Gradio URL (usually `http://127.0.0.1:7860`).

## Notes

- Default STT is local Whisper.
- Canary/Voxtral can run in two modes:
  - local Canary: NVIDIA NeMo SpeechLM2 runtime (`SALM`) and typically CUDA environment
  - local Voxtral: local vLLM Realtime server (`ws://127.0.0.1:8000/v1/realtime` by default)
  - remote endpoints, see `docs/REMOTE_STT.md`
- The assistant is forced to reply in English to stay compatible with Kokoro voices.
- Kokoro (pykokoro) downloads model/voice assets on first run (from Hugging Face) into your user cache.
