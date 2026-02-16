import asyncio

import numpy as np

from voicepipe.stt.canary_local import CanaryLocalOptions, CanaryLocalSTT
from voicepipe.stt.voxtral_local import VoxtralLocalOptions, VoxtralLocalSTT


def test_canary_local_missing_nemo_runtime():
    stt = CanaryLocalSTT(CanaryLocalOptions(model_id="nvidia/canary-qwen-2.5b", device="cpu"))
    audio = np.zeros((16000,), dtype=np.float32)
    try:
        stt.transcribe(audio, language="en")
        assert False, "Expected RuntimeError when NeMo is not installed"
    except RuntimeError as e:
        msg = str(e)
        assert "NeMo" in msg or "nemo" in msg


def test_voxtral_local_wraps_runtime_error():
    stt = VoxtralLocalSTT(VoxtralLocalOptions(ws_url="ws://127.0.0.1:9/v1/realtime"))
    try:
        asyncio.run(stt.transcribe(b"not-audio", language="en"))
        assert False, "Expected RuntimeError when local vLLM WS is unavailable"
    except RuntimeError as e:
        assert "vLLM Realtime server" in str(e)

