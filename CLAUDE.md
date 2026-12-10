# rt-dub — project context for Claude Code

## Goal
SaaS that translates a person's speech live in video meetings **and re-syncs their lips** to the
translated audio, in their own cloned voice. Target: all languages (launch with ~8 well-supported ones).
Open-source models only. Long-term product: works inside Zoom/Meet/Teams via a desktop app that
exposes a virtual camera + virtual mic (competitor Pinch moved away from its own meeting
platform toward plugging into existing meetings). A web meeting room (LiveKit) is acceptable as a demo.

## Current phase: Phase 0 — offline prototype + per-stage testing
Dub a recorded clip end to end, verify every stage on real hardware, measure latency.
All stages now run on the laptop (see Status). Next: run on AWS, improve mouth quality.

## Pipeline
```
audio -> Silero VAD (phrases) -> ASR -> LLM translation (per phrase, with context)
      -> voice-clone TTS -> timing layout (rtdub/timing.py) -> MuseTalk lip sync -> mux
video -> 25 fps -> extended to dubbed length (held frames where translation runs long) --^
```

## Model stack (all open source; check licenses before commercial use)
| Stage | Model | Notes |
|---|---|---|
| VAD | Silero VAD | MIT |
| ASR | Whisper large-v3 / large-v3-turbo via faster-whisper | default, multilingual |
| ASR (Arabic) | CohereLabs/cohere-transcribe-arabic-07-2026 | optional, 2B, too big for 4 GB |
| Translation | Qwen3 (4B on Ollama for small GPUs, 8B on vLLM) | OpenAI-compatible API; NLLB is non-commercial, avoid |
| TTS | Qwen3-TTS-12Hz-{0.6B,1.7B}-Base (Apache 2.0) | 10 langs: zh en ja ko de fr ru pt es it. **No Arabic output** |
| TTS (other langs) | Chatterbox Multilingual (MIT, 23 langs incl. ar, hi, tr) | planned; retired upstream Aug 2026, no updates |
| Lip sync | MuseTalk 1.5 (MIT) | separate conda env (torch 2.0.1, mmcv 2.0.1), called via subprocess |
| Rooms/agents (later) | LiveKit + LiveKit Agents (avatar-worker pattern) | write a custom MuseTalk avatar worker |

Avoid for paid product: SeamlessStreaming (CC-BY-NC), NLLB (non-commercial), CosyVoice 3 (academic disclaimer), CodeFormer.

## Repo layout
```
config.yaml        24 GB GPU, Arabic -> English
config_4gb.yaml    RTX 3050 4 GB laptop, Arabic source
config_en.yaml     RTX 3050 4 GB laptop, English -> French   <- use this for current tests
config_16gb.yaml   AWS g4dn.xlarge (T4 16 GB) / g6.xlarge (L4 24 GB)
config_kaggle.yaml Kaggle 2x T4 (free)        <- current cloud target
kaggle/rt_dub_kaggle.ipynb  Run All notebook for Kaggle
rtdub/
  common.py     config loading, ffmpeg helpers, Timer, free_gpu()
  vad.py        Silero VAD -> Segment(start, end, audio, text, translation)
  asr.py        CohereArabicASR, WhisperASR, build_asr(cfg)
  translate.py  Translator (OpenAI client, phrase history, Qwen3 no-think handling)
  tts.py        VoiceCloneTTS (Qwen3-TTS, voice prompt built once; x-vector mode if no ref text)
  timing.py     layout(): place clips at source times, speed up <= max_speedup, else push later;
                video_plan(): where to hold frames so video length == audio length
  lipsync.py    extend_video(), musetalk() subprocess runner, musetalk_python() (Win/Linux paths)
scripts/
  smoke_test.py     per-stage PASS/FAIL, time, GPU MB -> outputs/smoke/report.json, tts_out.wav
  dub_offline.py    full pipeline -> outputs/<run>/final.mp4, transcript.json, timings.json
  benchmark_asr.py  WER/CER/RTF on data/bench/*.wav + *.txt
  setup_musetalk.sh, setup_aws.sh, install_autostop.sh, start_llm.sh (Linux/AWS)
  tune_lipsync.py   runs several MuseTalk blending presets -> outputs/tune/compare.png
patches/musetalk_rtdub.patch  applied to MuseTalk @ c7513c2 by setup_musetalk.sh:
                  UNet weights load to CPU first (4 GB GPUs); parsing_mode lips / lips_wide
tests/test_timing.py  audio/video length stays in sync (no GPU needed)
README.md             GitHub front page (overview); detailed setup is in docs/SETUP.md
data/input/   phd_application _record.mp4 (2 min, English, 464x832 60fps, frontal face, full beard)
              test_15s.mp4 (speech tests), test_5s.mp4 (25 fps, lip-sync test)
data/reference/my_voice.wav   12 s voice-clone sample (24 kHz mono)
```

## Hardware / environment
- Dev laptop: Windows, **RTX 3050 laptop 4 GB VRAM** (+ Intel Iris, unusable for CUDA), conda env `rtdub` (Python 3.12).
  4 GB = offline tests only, one model on GPU at a time; LLM runs on CPU via Ollama (`qwen3:4b`).
  MuseTalk on 4 GB: ~minutes per few seconds of video (MuseTalk README: 8 s ≈ 5 min on 3050 Ti 4 GB).
- Real time needs a cloud GPU: AWS g6.xlarge (L4 24 GB, ~$0.80/h on-demand, ~$0.35/h spot) or
  g4dn.xlarge (T4 16 GB, ~$0.53/h). Budget: **$100 AWS credits**. New accounts need a
  "G and VT" vCPU quota increase (on-demand and spot are separate). Always stop instances;
  install_autostop.sh stops after 30 min idle.

## Status (updated Dec 8 2026)
- **Laptop (RTX 3050 4 GB, Windows): all 6 smoke-test stages PASS** with config_en.yaml
  (whisper small, Marian en-fr, Qwen3-TTS 0.6B, MuseTalk fp16 batch 2). Lip sync ~127 s for 5 s of video.
- Lip-sync quality: MuseTalk blurs the lower face, loses braces/teeth detail. Tested blending presets:
  **parsing_mode `lips` (our patch) is best** — keeps real beard/chin; `jaw` (default) smooths the beard.
  `bbox_shift` has no effect in v15. Remaining: soft lips/teeth inside the mouth → next: 1080p input, GFPGAN on mouth only.
- Windows gotchas solved: torch must be the CUDA build (driver 531 = CUDA 12.1 → torch 2.5.1+cu121; torch
  removed from requirements.txt); transformers needs torch>=2.6 for .bin weights (Marian loads safetensors);
  MuseTalk env needs huggingface_hub<1.0 and chumpy --no-build-isolation; MuseTalk output needs PYTHONUTF8.
- Face tracking: MuseTalk's face box jittered (width up to 44 px jumps on a 140 px face). Patch adds
  `--smooth_window N` (centred moving average) and `--fixed_bbox` (median size); configs use 5 + true.
  Unit-tested on synthetic jitter; not yet judged on video (compare outputs/tune/lips*.mp4).
  Live mode will need a causal filter (One-Euro) instead of the centred window (+80 ms otherwise).
- AWS: setup_aws.sh + setup_musetalk.sh include all of the above; not yet run on an instance.
  Quota request for G/VT on-demand (8 vCPU) pending in **eu-north-1 (Stockholm)** — use that region.
- **AWS blocked:** account is on the AWS *Free plan*, which doesn't allow GPU instances (g6.xlarge
  "not eligible"); upgrading = card charged after credits. User has no budget → **using Kaggle instead**:
  `kaggle/rt_dub_kaggle.ipynb` + `config_kaggle.yaml` (2× T4 16 GB, ~30 GPU h/week, free). Repo cloned to
  /tmp/rt-dub, MuseTalk in /tmp/MuseTalk with a uv venv (`MUSETALK_VENV=/tmp/musetalk-venv`), Ollama on
  GPU 1 (falls back to Marian), Qwen3-TTS in float32 (T4 has no bf16; `tts.dtype`). Not yet run on Kaggle.
  Free GPUs can't host a live meeting stream → real-time needs paid GPU / startup credits later.
- Ideas queued: colour-match the mouth, head-turn fallback, GFPGAN on mouth only, 1080p input,
  per-person MuseTalk fine-tune (training needs ~32 GB at batch 8 → try g6e.xlarge 48 GB).

### Earlier notes
- Done and verified: all modules compile; configs parse; shell scripts valid with LF endings;
  `tests/test_timing.py` passes (audio/video drift < 0.1 s, incl. overflow case).
- Written but **not yet run on a GPU**: ASR, translation, TTS, MuseTalk wrappers, smoke_test.py stages.
  APIs taken from official READMEs (qwen_tts.Qwen3TTSModel.generate_voice_clone /
  create_voice_clone_prompt; MuseTalk `python -m scripts.inference ... --version v15 --use_float16`).
  Expect small fixes on first real run.
- Windows risks: `qwen-tts` or MuseTalk's `mmcv` may not install natively → fall back to WSL2.

## How to run (Windows, Anaconda Prompt)
```bat
cd /d C:\Users\mhame\projects\lips_sync_translated_live\rt-dub
conda activate rtdub
python scripts\smoke_test.py --audio data\input\test_15s.mp4 --config config_en.yaml --stages env
python scripts\smoke_test.py --audio data\input\test_15s.mp4 --config config_en.yaml --stages vad asr
python scripts\smoke_test.py --audio data\input\test_15s.mp4 --config config_en.yaml --stages asr translate tts
:: lip sync, after MuseTalk is installed and config paths set:
python scripts\smoke_test.py --audio data\input\test_5s.mp4 --video data\input\test_5s.mp4 --config config_en.yaml
python tests\test_timing.py
```
Setup (once): Miniconda, `winget install Gyan.FFmpeg`, Ollama app + `ollama pull qwen3:4b`,
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126`, `pip install -r requirements.txt`.

## Next steps (in order)
1. Get smoke_test stages env → vad → asr → translate → tts passing on the laptop; fix bugs found.
2. Install MuseTalk (Windows steps from its README or WSL2), pass the lipsync stage on test_5s.mp4.
3. Multilingual: Whisper auto language detection; TTS router (Qwen3-TTS for its 10 langs,
   Chatterbox Multilingual otherwise); per-language support table in config.
4. Phase 1: streaming audio (Pipecat or LiveKit Agents): mic → VAD → ASR → LLM → TTS → virtual mic.
5. Phase 2+: on AWS, MuseTalk real-time server (cached face latents, `scripts.realtime_inference`),
   webcam ring buffer, live version of timing.py, `pyvirtualcam` output.
6. SaaS layer: Next.js + Supabase (auth, meetings, minutes), LiveKit rooms, GPU start/stop per
   scheduled meeting, billing via Lemon Squeezy/Paddle (Stripe doesn't onboard Tunisian businesses),
   consent recording at signup, visible "AI-translated" label, no media storage by default.

## Conventions
- Keep every stage behind a small interface (ASR, Translator, TTS, lip sync) so engines are swappable.
- Free GPU memory between stages (`free_gpu()`); small-GPU configs must load one model at a time.
- Any new pipeline logic that can be tested without a GPU gets a test in `tests/`.
- Only clone the user's own face/voice; keep the consent + "AI-translated" label requirements.
