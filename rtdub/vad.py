"""Split speech into phrases with Silero VAD.

The same phrase boundaries are what the real-time version will use to decide
when to send text to the translator.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class Segment:
    start: float          # seconds in source
    end: float
    audio: np.ndarray     # 16 kHz mono float32
    text: str = ""        # source transcript
    translation: str = ""


def load_wav16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path} must be 16 kHz (got {sr}); use common.extract_audio")
    return wav


def split_phrases(wav: np.ndarray, cfg: dict) -> list[Segment]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    vcfg = cfg["vad"]
    model = load_silero_vad()
    stamps = get_speech_timestamps(
        torch.from_numpy(wav), model, sampling_rate=16000,
        min_silence_duration_ms=vcfg["min_silence_ms"],
        speech_pad_ms=vcfg["speech_pad_ms"],
        max_speech_duration_s=vcfg["max_segment_s"],
        return_seconds=True,
    )
    segs = []
    for s in stamps:
        a, b = float(s["start"]), float(s["end"])
        segs.append(Segment(a, b, wav[int(a * 16000): int(b * 16000)]))
    return segs
