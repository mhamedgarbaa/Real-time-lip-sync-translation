#!/usr/bin/env python3
"""Try several MuseTalk blending settings on one clip and compare them in one image.

    python scripts\\tune_lipsync.py --config config_en.yaml
    python scripts\\tune_lipsync.py --config config_en.yaml --presets lips lips_smooth5 lips_smooth9

Uses data/input/test_5s.mp4 and the voice from the last smoke test (outputs/smoke/tts_out.wav)
unless you pass --video / --audio. Each preset is a full MuseTalk run (~2 min on a 4 GB laptop GPU).

Output in outputs/tune/:
    compare.png      one row per preset (first row = your original), same moments in each column
    <preset>.mp4     the full result of each preset, with audio
    summary.json     settings and run time per preset
Pick the best row, then copy its settings into the lipsync section of your config.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rtdub.common import ROOT, ffmpeg_bin, load_config, run, to_fps  # noqa: E402
from rtdub.lipsync import musetalk  # noqa: E402

PRESETS = {
    # MuseTalk's own default: replaces the whole lower face (beard included)
    "jaw_default": {"parsing_mode": "jaw", "extra_margin": 10, "left_cheek_width": 90, "right_cheek_width": 90},
    # smaller replaced area: less chin, narrower cheeks
    "jaw_tight":   {"parsing_mode": "jaw", "extra_margin": 0, "left_cheek_width": 60, "right_cheek_width": 60},
    # all face skin + lips (no cheek protection)
    "raw":         {"parsing_mode": "raw", "extra_margin": 10},
    # rt-dub patch: only the mouth + a margin; real beard and chin are kept
    "lips":        {"parsing_mode": "lips", "extra_margin": 10},
    # same, bigger margin, for when the new mouth opens wider than the original
    "lips_wide":   {"parsing_mode": "lips_wide", "extra_margin": 10},
    # lips + stabilised face box (rt-dub patch): less shaking / "breathing" of the mouth
    "lips_smooth5": {"parsing_mode": "lips", "extra_margin": 10, "smooth_window": 5, "fixed_bbox": True},
    "lips_smooth9": {"parsing_mode": "lips", "extra_margin": 10, "smooth_window": 9, "fixed_bbox": True},
}


def probe_size(ff: str, video: Path) -> tuple[int, int]:
    """Video width/height, read from ffmpeg's own output (no ffprobe needed)."""
    import re
    info = subprocess.run([ff, "-hide_banner", "-i", str(video)], capture_output=True,
                          text=True, errors="replace").stderr
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", info)
    if not m:
        raise RuntimeError(f"could not read the video size of {video}")
    return int(m.group(1)), int(m.group(2))


def strip(ff: str, video: Path, times: list[float], crop: str, out_png: Path, tmp: Path) -> Path:
    """One row: the mouth area at each time, side by side."""
    tiles = []
    for i, t in enumerate(times):
        tile = tmp / f"{out_png.stem}_{i}.png"
        run([ff, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
             "-vf", f"crop={crop},scale=220:220", str(tile)])
        tiles.append(tile)
    inputs = sum([["-i", str(p)] for p in tiles], [])
    run([ff, "-y", "-loglevel", "error", *inputs, "-filter_complex", f"hstack={len(tiles)}", str(out_png)])
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--video", type=Path, default=ROOT / "data" / "input" / "test_5s.mp4")
    ap.add_argument("--audio", type=Path, default=ROOT / "outputs" / "smoke" / "tts_out.wav")
    ap.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    ap.add_argument("--crop", default=None, help="ffmpeg crop w:h:x:y around the mouth (default: auto)")
    ap.add_argument("--times", nargs="+", type=float, default=[0.6, 1.6, 2.6, 3.6, 4.6])
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    if not args.audio.exists():
        sys.exit(f"No audio at {args.audio}. Run the smoke test tts stage first, or pass --audio.")
    out = ROOT / "outputs" / "tune"
    tmp = out / "_tiles"
    tmp.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_bin(cfg)

    v25 = to_fps(args.video, out / "input_25fps.mp4", cfg["lipsync"]["fps"], cfg)
    w, h = probe_size(ff, v25)
    side = int(min(w, h) * 0.65)
    crop = args.crop or f"{side}:{side}:{(w - side) // 2}:{int(h * 0.29)}"

    rows = [strip(ff, v25, args.times, crop, tmp / "row_00_original.png", tmp)]
    summary = []
    for n, name in enumerate(args.presets, 1):
        print(f"\n===== preset {n}/{len(args.presets)}: {name} {PRESETS[name]} =====")
        c = copy.deepcopy(cfg)
        c["lipsync"].update(PRESETS[name])
        t0 = time.perf_counter()
        try:
            res = musetalk(v25, args.audio, out / name, c)
            final = out / f"{name}.mp4"
            run([ff, "-y", "-loglevel", "error", "-i", str(res), "-i", str(args.audio), "-map", "0:v",
                 "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", str(final)])
            rows.append(strip(ff, final, args.times, crop, tmp / f"row_{n:02d}_{name}.png", tmp))
            status, row = "ok", len(rows)
        except Exception as e:  # keep going with the other presets
            status, row = f"FAIL: {type(e).__name__}: {str(e)[-300:]}", None
            print(status)
        summary.append({"row": row, "preset": name, **PRESETS[name], "status": status,
                        "seconds": round(time.perf_counter() - t0, 1)})

    inputs = sum([["-i", str(p)] for p in rows], [])
    run([ff, "-y", "-loglevel", "error", *inputs, "-filter_complex", f"vstack={len(rows)}",
         str(out / "compare.png")])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"compare.png rows (top to bottom):\n  row 1: original")
    for s in summary:
        where = f"row {s['row']}" if s["row"] else "not shown"
        print(f"  {where:<9}: {s['preset']:<12} {s['status'][:40]:<12} {s['seconds']}s")
    print(f"\nopen {out / 'compare.png'}  and the .mp4 files in {out}")


if __name__ == "__main__":
    main()
