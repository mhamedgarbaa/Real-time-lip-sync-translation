"""Lip sync with MuseTalk 1.5 (MIT), run in its own Python environment.

MuseTalk pins old torch/mmcv versions, so it lives in a separate conda env and
is called as a subprocess. Phase 2 replaces this with an in-process server
that caches face latents and streams frames.
"""
from __future__ import annotations

import os
import subprocess
import time
from collections import deque
from pathlib import Path

import yaml

from .common import ffmpeg_bin, resolve, run


def extend_video(video: Path, plan: list[tuple[float, float, float]], out: Path,
                 fps: int, cfg: dict) -> Path:
    """Build a video whose length matches the dubbed audio by holding frames where the
    translated speech ran long (see timing.video_plan)."""
    ff = ffmpeg_bin(cfg)
    parts, tmp = [], out.parent / "_vparts"
    tmp.mkdir(exist_ok=True)
    for i, (a, b, hold) in enumerate(plan):
        if b - a > 1e-3:
            p = tmp / f"{i:03d}_a.mp4"
            run([ff, "-y", "-loglevel", "error", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(video),
                 "-r", str(fps), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)])
            parts.append(p)
        if hold > 1e-3:
            p = tmp / f"{i:03d}_b.mp4"
            # hold the frame at time b (tpad clones the last frame)
            run([ff, "-y", "-loglevel", "error", "-ss", f"{max(0, b - 1 / fps):.3f}", "-i", str(video),
                 "-vf", f"trim=end_frame=1,tpad=stop_mode=clone:stop_duration={hold:.3f}",
                 "-r", str(fps), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)])
            parts.append(p)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", str(out)])
    return out


def musetalk_python(cfg: dict) -> Path:
    """MuseTalk env's python: bin/python on Linux/macOS, python.exe on Windows."""
    p = resolve(cfg["lipsync"]["musetalk_python"])
    if p.exists():
        return p
    env = p.parent.parent if p.parent.name == "bin" else p.parent
    for cand in (env / "python.exe", env / "bin" / "python"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"MuseTalk python not found at {p}. Set lipsync.musetalk_python in the config.")


def musetalk(video: Path, audio: Path, out_dir: Path, cfg: dict) -> Path:
    lc = cfg["lipsync"]
    mt_dir = resolve(lc["musetalk_dir"])
    py = str(musetalk_python(cfg))
    if not (mt_dir / "scripts" / "inference.py").exists():
        raise FileNotFoundError(f"MuseTalk not found at {mt_dir}. Run scripts/setup_musetalk.sh")

    out_dir.mkdir(parents=True, exist_ok=True)
    task_yaml = out_dir / "musetalk_task.yaml"
    task_yaml.write_text(yaml.safe_dump({"task_0": {
        "video_path": str(video.resolve()), "audio_path": str(audio.resolve()),
        "bbox_shift": lc["bbox_shift"]}}))

    v = lc["version"]
    weights = mt_dir / "models" / ("musetalkV15" if v == "v15" else "musetalk")
    cmd = [py, "-m", "scripts.inference",
           "--inference_config", str(task_yaml),
           "--result_dir", str(out_dir.resolve()),
           "--unet_model_path", str(weights / ("unet.pth" if v == "v15" else "pytorch_model.bin")),
           "--unet_config", str(weights / "musetalk.json"),
           "--version", v,
           "--batch_size", str(lc.get("batch_size", 8))]
    if lc.get("use_float16"):
        cmd.append("--use_float16")
    # Blending settings (MuseTalk v1.5). parsing_mode: jaw (MuseTalk default), raw,
    # lips / lips_wide (rt-dub patch: keeps the real beard and chin, replaces only the mouth).
    for key in ("extra_margin", "parsing_mode", "left_cheek_width", "right_cheek_width"):
        if lc.get(key) is not None:
            cmd += [f"--{key}", str(lc[key])]
    # Face-box stabilisation (rt-dub patch): smoothing over N frames, constant box size
    if lc.get("smooth_window"):
        cmd += ["--smooth_window", str(lc["smooth_window"])]
    if lc.get("fixed_bbox"):
        cmd.append("--fixed_bbox")
    if lc.get("ffmpeg_path"):
        cmd += ["--ffmpeg_path", lc["ffmpeg_path"]]
    t0 = time.time()
    # Stream MuseTalk's output live and keep the last lines, so a crash shows its real cause.
    tail: deque[str] = deque(maxlen=25)
    # UTF-8 output: MuseTalk prints non-ASCII characters, which crash on Windows' default
    # console encoding when stdout is a pipe.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
           # Jupyter/Kaggle set MPLBACKEND to an inline backend that MuseTalk's env doesn't have
           "MPLBACKEND": "Agg"}
    proc = subprocess.Popen(cmd, cwd=mt_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    for line in proc.stdout:
        print(line, end="")
        tail.append(line.rstrip())
    if proc.wait() != 0:
        raise RuntimeError("MuseTalk failed. Last output:\n" + "\n".join(tail))
    vids = [p for p in out_dir.rglob("*.mp4") if p.stat().st_mtime >= t0]
    if not vids:
        raise RuntimeError("MuseTalk finished but produced no mp4; check its log above.")
    return max(vids, key=lambda p: p.stat().st_mtime)
