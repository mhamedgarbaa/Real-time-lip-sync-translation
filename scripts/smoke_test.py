#!/usr/bin/env python3
"""Test each pipeline stage on its own and report PASS / FAIL, time and GPU memory.

Record yourself speaking for 10-20 s (phone or laptop mic is fine), then:

    python scripts/smoke_test.py --audio me.m4a --config config_4gb.yaml
    python scripts/smoke_test.py --audio me.m4a --video me.mp4 --config config_4gb.yaml   # + lip sync
    python scripts/smoke_test.py --audio me.m4a --stages env asr                          # only some stages

Your recording is also used as the voice-clone reference, so you need just one file.
Every stage runs even if an earlier one fails (with a fallback input), so you see all problems at once.
Results go to outputs/smoke/: report.json, tts_out.wav, lipsync_out.mp4.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rtdub.common import ROOT, extract_audio, free_gpu, load_config, run  # noqa: E402

STAGES = ["env", "vad", "asr", "translate", "tts", "lipsync"]
FALLBACK_TEXT = {"ar": "مرحبا، اليوم سنتحدث عن خطة المشروع للأسبوع القادم.",
                 "fr": "Bonjour, aujourd'hui nous parlons du plan du projet pour la semaine prochaine.",
                 "en": "Hello, today we will talk about the project plan for next week."}


def gpu_peak_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20)
    except ImportError:
        pass
    return None


def reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


class Runner:
    def __init__(self):
        self.results: list[dict] = []

    def stage(self, name: str, fn):
        print(f"\n===== {name} =====")
        reset_peak()
        t0 = time.perf_counter()
        try:
            info = fn() or {}
            status = "PASS"
        except Exception as e:  # report and keep going
            traceback.print_exc()
            info, status = {"error": f"{type(e).__name__}: {e}"[-1500:]}, "FAIL"
        dt = round(time.perf_counter() - t0, 2)
        row = {"stage": name, "status": status, "seconds": dt, "gpu_peak_mb": gpu_peak_mb(), **info}
        self.results.append(row)
        print(f"-> {status} in {dt}s  {json.dumps({k: v for k, v in info.items()}, ensure_ascii=False)[:300]}")
        free_gpu()
        return status == "PASS"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", type=Path, help="your 10-20 s recording (any format)")
    ap.add_argument("--video", type=Path, help="optional face video for the lip-sync test")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    out = ROOT / "outputs" / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    R = Runner()
    ctx: dict = {}

    if "env" in args.stages:
        def env():
            info = {"python": platform.python_version(), "os": platform.system(),
                    "ffmpeg": bool(shutil.which("ffmpeg") or cfg["lipsync"].get("ffmpeg_path"))}
            import torch
            info["torch"] = torch.__version__
            info["cuda"] = torch.cuda.is_available()
            if info["cuda"]:
                p = torch.cuda.get_device_properties(0)
                info["gpu"] = p.name
                info["vram_gb"] = round(p.total_memory / 2**30, 1)
            if not info["ffmpeg"]:
                raise RuntimeError("ffmpeg not found on PATH")
            if not info["cuda"]:
                raise RuntimeError("PyTorch can't see the GPU: install the CUDA build of torch")
            return info
        R.stage("env", env)

    wav = None
    if args.audio:
        wav = extract_audio(args.audio, out / "input_16k.wav", cfg=cfg)

    if "vad" in args.stages:
        def vad():
            if wav is None:
                raise RuntimeError("pass --audio")
            from rtdub.vad import load_wav16k, split_phrases
            segs = split_phrases(load_wav16k(wav), cfg)
            ctx["segs"] = segs
            if not segs:
                raise RuntimeError("no speech found in the recording")
            return {"phrases": len(segs), "first": [round(segs[0].start, 2), round(segs[0].end, 2)]}
        R.stage("vad", vad)

    if "asr" in args.stages:
        def asr():
            if wav is None:
                raise RuntimeError("pass --audio")
            from rtdub.asr import build_asr
            from rtdub.vad import load_wav16k
            audio = load_wav16k(wav)
            m = build_asr(cfg)
            t0 = time.perf_counter()
            text = m.transcribe(audio)
            rtf = (time.perf_counter() - t0) / (len(audio) / 16000)
            ctx["text"] = text
            del m
            if not text.strip():
                raise RuntimeError("empty transcript")
            return {"backend": cfg["asr"]["backend"], "rtf": round(rtf, 3), "text": text}
        R.stage("asr", asr)

    if "translate" in args.stages:
        def translate():
            from rtdub.translate import build_translator
            src = ctx.get("text") or FALLBACK_TEXT.get(cfg["source_language"], FALLBACK_TEXT["en"])
            t0 = time.perf_counter()
            out_text = build_translator(cfg)(src)
            ctx["translation"] = out_text
            if not out_text:
                raise RuntimeError("empty translation")
            return {"model": cfg["translation"]["model"], "latency_s": round(time.perf_counter() - t0, 2),
                    "translation": out_text}
        ok = R.stage("translate", translate)
        if not ok and cfg["translation"].get("backend", "llm") == "llm":
            print("   hint: is the LLM server running?  ollama pull qwen3:4b  (Ollama app must be open)")

    if "tts" in args.stages:
        def tts():
            import soundfile as sf
            from rtdub.common import resolve
            from rtdub.tts import VoiceCloneTTS
            ref = resolve(cfg["tts"]["reference_audio"])
            if not ref.exists():
                if wav is None:
                    raise RuntimeError(f"no voice reference at {ref} and no --audio")
                cfg["tts"]["reference_audio"] = str(wav)  # use your recording as the voice sample
                cfg["tts"]["reference_text"] = ""
            text = ctx.get("translation") or FALLBACK_TEXT["en"]
            m = VoiceCloneTTS(cfg)
            t0 = time.perf_counter()
            audio, sr = m.synth(text)
            gen = time.perf_counter() - t0
            dur = len(audio) / sr
            sf.write(out / "tts_out.wav", audio, sr)
            ctx["tts_wav"] = out / "tts_out.wav"
            del m
            return {"audio_s": round(dur, 2), "gen_s": round(gen, 2), "rtf": round(gen / max(dur, 1e-6), 3),
                    "file": str(out / "tts_out.wav")}
        R.stage("tts", tts)

    if "lipsync" in args.stages:
        def lipsync():
            if not args.video:
                raise RuntimeError("skipped: pass --video to test lip sync")
            if "tts_wav" not in ctx and (out / "tts_out.wav").exists():
                ctx["tts_wav"] = out / "tts_out.wav"  # reuse the voice from an earlier run
            if "tts_wav" not in ctx:
                raise RuntimeError("needs the tts stage to pass first")
            from rtdub.common import ffmpeg_bin, to_fps
            from rtdub.lipsync import musetalk
            v = to_fps(args.video, out / "video_25fps.mp4", cfg["lipsync"]["fps"], cfg)
            res = musetalk(v, ctx["tts_wav"], out / "musetalk", cfg)
            final = out / "lipsync_out.mp4"
            run([ffmpeg_bin(cfg), "-y", "-loglevel", "error", "-i", str(res), "-i", str(ctx["tts_wav"]),
                 "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", str(final)])
            return {"file": str(final)}
        R.stage("lipsync", lipsync)

    print("\n" + "=" * 64)
    print(f"{'stage':<11}{'status':<8}{'seconds':>9}{'GPU MB':>9}   note")
    for r in R.results:
        note = r.get("error") or r.get("text") or r.get("translation") or r.get("file") or ""
        print(f"{r['stage']:<11}{r['status']:<8}{r['seconds']:>9}{str(r['gpu_peak_mb'] or '-'):>9}   {str(note)[:60]}")
    (out / "report.json").write_text(json.dumps(R.results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport: {out / 'report.json'}")


if __name__ == "__main__":
    main()
