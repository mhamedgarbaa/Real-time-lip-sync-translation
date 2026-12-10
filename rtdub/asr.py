"""ASR backends behind one interface: transcribe(audio_16k) -> str."""
from __future__ import annotations

import numpy as np


class ASR:
    def transcribe(self, audio: np.ndarray) -> str:  # pragma: no cover
        raise NotImplementedError


class CohereArabicASR(ASR):
    """Cohere Transcribe Arabic (dialects + Arabic/English code-switching)."""

    def __init__(self, model_id: str, device: str):
        import torch
        from transformers import pipeline

        self.pipe = pipeline(
            "automatic-speech-recognition", model=model_id,
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            device=device, trust_remote_code=True,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        out = self.pipe({"raw": audio, "sampling_rate": 16000})
        return out["text"].strip()


class WhisperASR(ASR):
    """faster-whisper (CTranslate2) — the baseline to beat."""

    def __init__(self, size: str, device: str, compute_type: str, language: str):
        from faster_whisper import WhisperModel

        dev = "cuda" if device.startswith("cuda") else "cpu"
        idx = int(device.split(":")[1]) if ":" in device else 0
        self.model = WhisperModel(size, device=dev, device_index=idx,
                                  compute_type=compute_type if dev == "cuda" else "int8")
        self.language = language

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(audio, language=self.language, beam_size=1,
                                        vad_filter=False, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


def build_asr(cfg: dict, backend: str | None = None) -> ASR:
    a = cfg["asr"]
    backend = backend or a["backend"]
    if backend == "cohere":
        return CohereArabicASR(a["cohere_model"], cfg["device"])
    if backend == "whisper":
        return WhisperASR(a["whisper_model"], cfg["device"], a["whisper_compute_type"],
                          cfg["source_language"])
    raise ValueError(f"unknown ASR backend: {backend}")
