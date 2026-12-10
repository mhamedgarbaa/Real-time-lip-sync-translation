"""Place translated phrases on the source timeline.

This is the heart of the lip-sync problem: translated speech has a different
length from the original. Phase 0 policy (offline):

1. Each translated phrase starts where the source phrase started.
2. If it would run into the next phrase, compress it up to `max_speedup`.
3. If it still doesn't fit, push the following phrases later (the timeline grows).

The returned `video_plan` says how long each stretch of source video must be
held, so the video can be extended to match (freeze/idle frames), which is the
same decision the real-time compositor will make.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Placed:
    src_start: float
    src_end: float
    out_start: float
    out_dur: float
    speedup: float


def time_stretch(wav: np.ndarray, factor: float) -> np.ndarray:
    """Speed up speech by `factor` without changing pitch (WSOLA-lite via torchaudio if present)."""
    if abs(factor - 1.0) < 1e-3:
        return wav
    try:
        import torch
        import torchaudio.functional as AF

        spec = torch.stft(torch.from_numpy(wav), n_fft=1024, hop_length=256,
                          window=torch.hann_window(1024), return_complex=True)
        phase_adv = torch.linspace(0, np.pi * 256, spec.shape[-2])[..., None]
        stretched = AF.phase_vocoder(spec, factor, phase_adv)
        out = torch.istft(stretched, n_fft=1024, hop_length=256, window=torch.hann_window(1024))
        return out.numpy().astype(np.float32)
    except ImportError:  # crude fallback: resample (changes pitch slightly)
        n = int(len(wav) / factor)
        return np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype(np.float32)


def layout(src_spans: list[tuple[float, float]], clips: list[np.ndarray], sr: int,
           max_speedup: float, src_total: float) -> tuple[np.ndarray, list[Placed]]:
    placed: list[Placed] = []
    shift = 0.0  # how far the output timeline has drifted behind the source
    out_clips = []
    for i, ((s, e), clip) in enumerate(zip(src_spans, clips)):
        start = s + shift
        next_src = src_spans[i + 1][0] if i + 1 < len(src_spans) else src_total
        room = (next_src + shift) - start
        dur = len(clip) / sr
        speed = 1.0
        if dur > room > 0:
            speed = min(max_speedup, dur / room)
            clip = time_stretch(clip, speed)
            dur = len(clip) / sr
        overflow = max(0.0, (start + dur) - (next_src + shift))
        shift += overflow
        placed.append(Placed(s, e, start, dur, speed))
        out_clips.append(clip)

    total = max(src_total + shift, max((p.out_start + p.out_dur for p in placed), default=0))
    track = np.zeros(int(np.ceil(total * sr)) + 1, dtype=np.float32)
    for p, clip in zip(placed, out_clips):
        a = int(p.out_start * sr)
        track[a:a + len(clip)] += clip[: len(track) - a]
    return np.clip(track, -1, 1), placed


def video_plan(placed: list[Placed], src_total: float) -> list[tuple[float, float, float]]:
    """Return (src_from, src_to, hold_extra_s): after showing src_from..src_to, hold the
    last frame (or loop idle frames) for hold_extra_s so video stays aligned with audio."""
    plan, cursor, prev_shift = [], 0.0, 0.0
    for i, p in enumerate(placed):
        cur_shift = p.out_start - p.src_start
        if cur_shift - prev_shift > 1e-3:
            plan.append((cursor, p.src_start, cur_shift - prev_shift))
            cursor = p.src_start
        prev_shift = cur_shift
    end_shift = max(0.0, (placed[-1].out_start + placed[-1].out_dur) - src_total - prev_shift) if placed else 0
    plan.append((cursor, src_total, end_shift))
    return plan
