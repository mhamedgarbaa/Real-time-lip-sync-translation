#!/usr/bin/env python3
"""Phase 0: dub a recorded clip end to end and measure each stage.

    python scripts/dub_offline.py data/input/me_arabic.mp4 --out outputs/run1

Writes:
    transcript.json   source phrases, translations, timing decisions
    dubbed_audio.wav  translated speech in your cloned voice
    video_25fps_extended.mp4  source video stretched to the dubbed length
    final.mp4         lip-synced result
    timings.json      seconds per stage (compare against the latency budget)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rtdub.asr import build_asr  # noqa: E402
from rtdub.common import Timer, extract_audio, ffmpeg_bin, free_gpu, load_config, run, to_fps  # noqa: E402
from rtdub.lipsync import extend_video, musetalk  # noqa: E402
from rtdub.timing import layout, video_plan  # noqa: E402
from rtdub.translate import build_translator  # noqa: E402
from rtdub.tts import VoiceCloneTTS  # noqa: E402
from rtdub.vad import load_wav16k, split_phrases  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/run"))
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--asr", choices=["cohere", "whisper"], default=None)
    ap.add_argument("--skip-lipsync", action="store_true", help="stop after dubbed audio")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    T = Timer()
    fps = cfg["lipsync"]["fps"]

    with T.stage("prep"):
        src_wav_path = extract_audio(args.video, out / "source_16k.wav", cfg=cfg)
        wav = load_wav16k(src_wav_path)
        src_total = len(wav) / 16000
        segs = split_phrases(wav, cfg)
    print(f"{len(segs)} phrases in {src_total:.1f}s of audio")

    with T.stage("asr_load"):
        asr = build_asr(cfg, args.asr)
    with T.stage("asr"):
        for s in segs:
            s.text = asr.transcribe(s.audio)
    del asr
    free_gpu()

    tr = build_translator(cfg)
    with T.stage("translate"):
        for s in segs:
            s.translation = tr(s.text)
            print(f"  {s.start:6.2f}s  {s.text}\n          -> {s.translation}")

    with T.stage("tts_load"):
        tts = VoiceCloneTTS(cfg)
    clips, sr = [], cfg["timing"]["sample_rate"]
    with T.stage("tts"):
        for s in segs:
            if s.translation:
                clip, sr = tts.synth(s.translation)
            else:
                clip = np.zeros(1, dtype=np.float32)
            clips.append(clip)
    del tts
    free_gpu()

    with T.stage("timing"):
        track, placed = layout([(s.start, s.end) for s in segs], clips, sr,
                               cfg["timing"]["max_speedup"], src_total)
        sf.write(out / "dubbed_audio.wav", track, sr)
        plan = video_plan(placed, src_total)

    report = [{
        "src": [round(s.start, 2), round(s.end, 2)], "text": s.text, "translation": s.translation,
        "out_start": round(p.out_start, 2), "out_dur": round(p.out_dur, 2),
        "src_dur": round(s.end - s.start, 2), "speedup": round(p.speedup, 2),
    } for s, p in zip(segs, placed)]
    (out / "transcript.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    ratios = [r["out_dur"] / r["src_dur"] for r in report if r["src_dur"] > 0]
    extra = {"phrases": len(segs), "source_s": round(src_total, 2), "dubbed_s": round(len(track) / sr, 2),
             "duration_ratio_mean": round(float(np.mean(ratios)), 2) if ratios else None}

    if not args.skip_lipsync:
        with T.stage("video_prep"):
            v25 = to_fps(args.video, out / "video_25fps.mp4", fps, cfg)
            vext = extend_video(v25, plan, out / "video_25fps_extended.mp4", fps, cfg)
        with T.stage("lipsync"):
            synced = musetalk(vext, out / "dubbed_audio.wav", out / "musetalk", cfg)
        with T.stage("mux"):
            run([ffmpeg_bin(cfg), "-y", "-loglevel", "error", "-i", str(synced),
                 "-i", str(out / "dubbed_audio.wav"), "-map", "0:v", "-map", "1:a",
                 "-c:v", "copy", "-c:a", "aac", "-shortest", str(out / "final.mp4")])
        print(f"done -> {out / 'final.mp4'}")

    T.dump(out / "timings.json", extra)
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    main()
