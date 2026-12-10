"""Checks that dubbed audio and extended video stay the same length.
Run: python tests/test_timing.py   (needs only numpy, soundfile, pyyaml, ffmpeg)"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rtdub.timing import layout, video_plan
from rtdub.lipsync import extend_video

SR = 24000
def check(translated_lengths):
    spans = [(0.5, 2.0), (2.5, 4.0), (5.0, 6.0)]
    clips = [np.full(int(d * SR), 0.1, np.float32) for d in translated_lengths]
    track, placed = layout(spans, clips, SR, 1.25, 7.0)
    plan = video_plan(placed, 7.0)
    audio_s = len(track) / SR
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=size=320x240:rate=25", "-t", "7", "-pix_fmt", "yuv420p",
                        str(d / "src.mp4")], check=True)
        out = extend_video(d / "src.mp4", plan, d / "ext.mp4", 25, {})
        video_s = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                        "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout)
    print(f"translated={translated_lengths} audio={audio_s:.2f}s video={video_s:.2f}s")
    assert abs(audio_s - video_s) < 0.1, "audio/video drift"

check((1.2, 2.6, 1.5))   # fits after mild speed-up
check((1.2, 4.0, 2.2))   # overflows: timeline pushed, frames held
print("ok")
