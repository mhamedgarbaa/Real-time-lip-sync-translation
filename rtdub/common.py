"""Config loading, ffmpeg helpers and a small stage timer."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Resolve a config path relative to the project root, expanding ~."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (ROOT / p).resolve()


def ffmpeg_bin(cfg: dict | None = None) -> str:
    folder = (cfg or {}).get("lipsync", {}).get("ffmpeg_path") or ""
    exe = str(Path(folder) / "ffmpeg") if folder else shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found. Install it or set lipsync.ffmpeg_path.")
    return exe


def run(cmd: list[str], **kw) -> None:
    subprocess.run(cmd, check=True, **kw)


def extract_audio(video: Path, out_wav: Path, sr: int = 16000, cfg: dict | None = None) -> Path:
    run([ffmpeg_bin(cfg), "-y", "-loglevel", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(sr), str(out_wav)])
    return out_wav


def to_fps(video: Path, out: Path, fps: int = 25, cfg: dict | None = None) -> Path:
    """MuseTalk is trained at 25 fps; re-encode input to match."""
    run([ffmpeg_bin(cfg), "-y", "-loglevel", "error", "-i", str(video),
         "-r", str(fps), "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)])
    return out


@dataclass
class Timer:
    """Records wall-clock time per stage so you can compare against the latency budget."""
    stages: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.stages[name] = self.stages.get(name, 0.0) + dt
            print(f"[{name}] {dt:.2f}s")

    def dump(self, path: Path, extra: dict | None = None) -> None:
        data = {"stages_s": {k: round(v, 3) for k, v in self.stages.items()}, **(extra or {})}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def free_gpu() -> None:
    """Release GPU memory after a stage so the next model fits on small cards."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
