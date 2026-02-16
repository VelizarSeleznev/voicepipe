from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np


@dataclass(frozen=True)
class CanaryLocalOptions:
    model_id: str = "nvidia/canary-qwen-2.5b"
    device: str = "auto"  # auto|cpu|cuda
    trust_remote_code: bool = True  # kept for config symmetry; not used by NeMo path


class CanaryLocalSTT:
    """
    Local Canary-Qwen transcriber using NVIDIA NeMo SpeechLM2 SALM runtime.
    """

    def __init__(self, opts: CanaryLocalOptions):
        self.opts = opts
        self._model = None

    def _resolve_device(self) -> str:
        if self.opts.device != "auto":
            return self.opts.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from nemo.collections.speechlm2.models import SALM  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Canary local requires NVIDIA NeMo SpeechLM2 runtime. "
                "Install NeMo and run on a CUDA-capable setup."
            ) from e

        try:
            model = SALM.from_pretrained(self.opts.model_id)
            model.eval()
            self._model = model
        except Exception as e:
            msg = str(e)
            if "Unrecognized model" in msg or "model_type" in msg:
                raise RuntimeError(
                    "Canary-Qwen is not a Hugging Face Transformers-native ASR model. "
                    "Use NeMo SALM runtime for local Canary."
                ) from e
            raise RuntimeError(f"Failed to load local Canary model `{self.opts.model_id}`: {e}") from e

    def transcribe(self, audio_f32_16k: np.ndarray, language: str | None) -> str:
        self._ensure_model()
        assert self._model is not None
        try:
            import soundfile as sf
        except Exception as e:  # pragma: no cover
            raise RuntimeError("Canary local requires `soundfile` for temporary WAV I/O.") from e

        audio = np.asarray(audio_f32_16k, dtype=np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            sf.write(str(tmp_path), audio, 16000)

            # NeMo models usually expose transcribe() with file paths.
            result = self._model.transcribe([str(tmp_path)])
            if isinstance(result, list) and result:
                return str(result[0]).strip()
            return str(result or "").strip()
        except Exception as e:
            raise RuntimeError(
                "Local Canary inference failed via NeMo runtime. "
                "Check NeMo/CUDA compatibility and model support."
            ) from e
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

