#!/usr/bin/env python3
"""Compare ASR backends on YOUR speech (WER, CER, real-time factor).

Put pairs in data/bench/:  clip01.wav + clip01.txt (correct transcript, UTF-8).
Record 20-30 short clips in the dialect you'll actually speak in meetings.

    python scripts/benchmark_asr.py --backends cohere whisper
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jiwer  # noqa: E402

from rtdub.asr import build_asr  # noqa: E402
from rtdub.common import ROOT, extract_audio, load_config  # noqa: E402
from rtdub.vad import load_wav16k  # noqa: E402

DIACRITICS = re.compile(r"[ً-ْٰـ]")  # harakat + tatweel


def normalize_ar(t: str) -> str:
    t = DIACRITICS.sub("", t)
    t = re.sub("[إأآا]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["cohere", "whisper"])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "bench")
    args = ap.parse_args()
    cfg = load_config()

    pairs = []
    for txt in sorted(args.data.glob("*.txt")):
        audio = next((txt.with_suffix(e) for e in (".wav", ".mp3", ".m4a", ".flac")
                      if txt.with_suffix(e).exists()), None)
        if audio:
            pairs.append((audio, txt.read_text(encoding="utf-8")))
    if not pairs:
        sys.exit(f"No audio+txt pairs in {args.data}")

    tmp = args.data / "_16k"
    tmp.mkdir(exist_ok=True)
    clips = [(load_wav16k(extract_audio(a, tmp / (a.stem + ".wav"))), ref) for a, ref in pairs]
    total_audio = sum(len(w) for w, _ in clips) / 16000

    results = {}
    for b in args.backends:
        print(f"\n== {b} ==")
        asr = build_asr(cfg, b)
        asr.transcribe(clips[0][0])  # warm-up
        hyps, t0 = [], time.perf_counter()
        for w, _ in clips:
            hyps.append(asr.transcribe(w))
        dt = time.perf_counter() - t0
        refs_n = [normalize_ar(r) for _, r in clips]
        hyps_n = [normalize_ar(h) for h in hyps]
        results[b] = {"wer": round(jiwer.wer(refs_n, hyps_n), 4),
                      "cer": round(jiwer.cer(refs_n, hyps_n), 4),
                      "rtf": round(dt / total_audio, 3),
                      "samples": [{"ref": r, "hyp": h} for (_, r), h in list(zip(clips, hyps))[:5]]}
        print({k: v for k, v in results[b].items() if k != "samples"})
        del asr

    out = ROOT / "outputs" / "asr_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {out}  (RTF < 0.3 is comfortable for real time)")


if __name__ == "__main__":
    main()
