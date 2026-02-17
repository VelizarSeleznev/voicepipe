# AGENTS.md — voicepipe notes and guardrails

## Scope
These instructions apply to the whole project at `/Users/velizard/Projects/voicepipe`.

## What was implemented
- End-to-end local voice chat on macOS: `STT -> LM Studio LLM -> Kokoro TTS`.
- RU speech input path with EN-only assistant output for TTS.
- VAD auto-stop flow (no hold-to-talk) + manual fallback.
- STT backends switcher: Whisper local, Canary local/remote, Voxtral local/remote.
- LLM model switcher via LM Studio API.

## Technical assessment (what worked / what failed)
1. **Worked reliably**
   - Whisper local STT.
   - LM Studio chat + model discovery.
   - Kokoro synthesis and TTS sanitization.
   - VAD endpointing and mic activity indication.

2. **Main failure cause discovered**
   - Gradio `Audio(streaming=True)` (HLS path) caused frontend errors:
     - `Container not found`
     - `HLS levelEmptyError / No Segments found in Playlist`
   - Result: missing first chunk, repeated restarts, and unstable multi-turn playback.

3. **Stabilization applied**
   - Switched away from HLS audio component behavior.
   - Kept **parallel generation** by queuing sentence-level TTS chunks and emitting playable audio updates as standard tuples.
   - Added first-chunk batching and minimum gap between chunk updates to reduce dropped starts.
   - Added autoplay JS “kick” to force `audio.play()` repeatedly during active interaction.
   - Added dedicated `history_state` (separate from Chatbot rendering) for stable multi-turn context handling.

## STT backend reality constraints
- `canary_local` is **not** plain Transformers ASR; local path expects NVIDIA NeMo SpeechLM2 runtime (practically CUDA-oriented).
- `voxtral_local` expects a running local vLLM Realtime WS endpoint.
- On typical macOS-only setups, Whisper local remains the reliable default.

## Behavioral guardrails for future edits
- Do **not** re-enable Gradio HLS streaming (`Audio(streaming=True)`) unless frontend stability is re-validated.
- Preserve `history_state` and do not rely only on Chatbot value for context.
- Keep TTS text sanitized before synthesis.
- If chunked playback is changed, keep first-chunk buffering logic; this protects autoplay reliability.
- Keep clear runtime error messages for unsupported local backends instead of raw tracebacks.

## Validation checklist before handoff
1. `pytest -q` must pass.
2. App must build (`build_app()` smoke check).
3. Manual UI test: at least 2 consecutive turns with audible output on each turn.
4. Browser console should not show HLS playlist errors.

## Git recovery points
- `98b8da8` — initial baseline snapshot.
- `e69860e` — multi-turn history/state stabilization.
- `f48492b` — disabled fragile HLS streaming path.
- `62d66cc` — restored parallel chunk playback + autoplay kick.
- `689e5fc` — improved first-chunk reliability (batching/gap tuning).
