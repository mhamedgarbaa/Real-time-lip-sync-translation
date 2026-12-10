# rt-dub: real-time meeting translation with lip sync (open source)

You speak Arabic (any dialect) in a meeting. Others hear you in another language,
in your own voice, and see your lips move with the new words.

This is **Phase 0: the offline prototype.** It dubs a recorded clip end to end so you
can choose models and measure latency before building the real-time version.

```
mic/video file ─► Silero VAD ─► ASR ─► LLM translation ─► Qwen3-TTS (your voice)
                                                               │
video ─► 25 fps ─► extend to dubbed length ─► MuseTalk 1.5 ◄───┘ ─► final.mp4
```

| Stage | Model | License |
|---|---|---|
| VAD | Silero VAD | MIT |
| ASR | Cohere Transcribe Arabic (default) / Whisper large-v3 | check model card / MIT |
| Translation | Qwen3-8B via vLLM | Apache 2.0 |
| TTS | Qwen3-TTS 1.7B Base (voice clone) | Apache 2.0 |
| Lip sync | MuseTalk 1.5 | MIT |

> Qwen3-TTS speaks Chinese, English, Japanese, Korean, German, French, Russian,
> Portuguese, Spanish and Italian. It does **not** output Arabic, so this setup covers
> Arabic → those languages.

## Hardware

One NVIDIA GPU with 24 GB (RTX 3090/4090, A10G, L4) runs everything. For 12–16 GB, use
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` and a 4B LLM, or run the LLM on another machine.
Linux or WSL2 recommended. Needs `ffmpeg` and `conda`.

### Running on a 4 GB GPU (RTX 3050 laptop)

Use `config_4gb.yaml`: Whisper large-v3-turbo (int8), Qwen3-4B on the **CPU** through Ollama,
Qwen3-TTS 0.6B, MuseTalk in fp16 with a small batch. Only one model sits on the GPU at a time.

```bash
ollama pull qwen3:4b          # instead of scripts/start_llm.sh
python scripts/dub_offline.py data/input/test.mp4 --config config_4gb.yaml --out outputs/run1
```

Expect the lip-sync step to be slow (minutes for a short clip). That's fine for Phase 0.
**Real time won't run on 4 GB.** For Phases 2+, rent a cloud GPU by the hour and run the
same open-source models there (see "Cloud GPU mode" in the roadmap).

## Testing each stage (start here)

`scripts/smoke_test.py` runs every stage on its own and prints PASS/FAIL, time and GPU memory.
Record yourself talking for 10–20 s; the same recording is used as your voice-clone sample.

**On your Windows laptop (RTX 3050, native, no WSL needed for stages 1–5)**

1. Install: [Miniconda](https://docs.anaconda.com/miniconda/), FFmpeg (`winget install Gyan.FFmpeg`),
   [Ollama for Windows](https://ollama.com/download), Git.
2. In *Anaconda Prompt*, from the `rt-dub` folder:
   ```bat
   conda create -n rtdub python=3.12 -y
   conda activate rtdub
   :: CUDA build of PyTorch first: copy the exact command from https://pytorch.org/get-started/locally/
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ollama pull qwen3:4b
   ```
3. Run the stages without lip sync first:
   ```bat
   python scripts\smoke_test.py --audio C:\path\to\me.m4a --config config_4gb.yaml --stages env vad asr translate tts
   ```
   Listen to `outputs\smoke\tts_out.wav`: it should be your voice speaking the translation.
4. Lip sync: install MuseTalk in its own env using the **Windows** steps in its README
   (Python 3.10, `download_weights.bat`), then in `config_4gb.yaml` set
   `musetalk_dir` to the MuseTalk folder and `musetalk_python` to
   `C:\Users\<you>\miniconda3\envs\MuseTalk\python.exe`. Then:
   ```bat
   python scripts\smoke_test.py --audio me.m4a --video me_5s.mp4 --config config_4gb.yaml
   ```
   Use a **5-second** face clip: on 4 GB this step takes minutes.

If a package won't install on Windows (most likely `qwen-tts` or MuseTalk's `mmcv`), use WSL2 (Ubuntu)
and the Linux steps below; the code is the same.

## Setup (3 environments)

```bash
# 1. main env
conda create -n rtdub python=3.12 -y && conda activate rtdub
pip install -r requirements.txt
pip install flash-attn --no-build-isolation      # optional; else set tts.attn_implementation: sdpa

# 2. LLM server env
conda create -n vllm python=3.12 -y && conda activate vllm
pip install vllm
bash scripts/start_llm.sh                        # leave running; serves on :8000

# 3. MuseTalk env (old torch pins, kept separate)
bash scripts/setup_musetalk.sh                   # clones to ../MuseTalk, downloads weights
```

Then edit `config.yaml`: set `lipsync.musetalk_python` to the path the setup script printed,
and choose `target_language`.

## Prepare your data

| File | What |
|---|---|
| `data/reference/my_voice.wav` | 5–15 s of you speaking clearly, no music/echo. Used to clone your voice. |
| `data/input/*.mp4` | A test clip: you speaking Arabic, face to camera, steady light, 15–60 s. |
| `data/bench/clipNN.wav` + `clipNN.txt` | 20–30 short clips + correct transcripts, for the ASR benchmark. |

## Run

```bash
conda activate rtdub

# 1. Pick the ASR model on YOUR dialect
python scripts/benchmark_asr.py --backends cohere whisper

# 2. Audio only first (fast check of ASR + translation + voice)
python scripts/dub_offline.py data/input/test.mp4 --out outputs/run1 --skip-lipsync

# 3. Full pipeline with lip sync
python scripts/dub_offline.py data/input/test.mp4 --out outputs/run1

# Sanity test of the timing logic (no GPU needed)
python tests/test_timing.py
```

Outputs in `outputs/run1/`: `final.mp4`, `dubbed_audio.wav`, `transcript.json`
(every phrase with its translation, duration and speed-up), `timings.json` (seconds per stage).

## How timing works (`rtdub/timing.py`)

Translated speech is rarely the same length as the original. For each phrase:

1. Start the translation where the original phrase started.
2. If it would run into the next phrase, speed it up (max `timing.max_speedup`, default 1.25×).
3. If it still doesn't fit, push later phrases back and **hold video frames** so the
   video stays exactly as long as the audio. MuseTalk then redraws the mouth on those frames.

`duration_ratio_mean` in `timings.json` tells you how much longer the translation tends to be.
If it's well above 1.2, tighten the "keep it short" instruction in `rtdub/translate.py`.

## What to check in Phase 0 (exit criteria)

- [ ] ASR WER on your own clips is acceptable (aim below ~25% for dialect speech)
- [ ] Translations are correct and roughly as short as the source
- [ ] Cloned voice sounds like you in the target language
- [ ] Lips in `final.mp4` match the new audio; try `lipsync.bbox_shift` (−7…+7) if the mouth opens too much or too little
- [ ] Per-phrase stage times in `timings.json` add up to roughly 2 s (ASR + LLM + TTS first audio)

## Roadmap

| Phase | Goal | Key work |
|---|---|---|
| **0 (this)** | Offline dub of a clip | model choice, quality, latency per stage |
| 1 | Streaming audio | Pipecat pipeline: mic → VAD → ASR → LLM → TTS → virtual mic |
| 2 | Real-time lip sync | webcam ring buffer, MuseTalk as a server with cached face latents (`scripts.realtime_inference`), virtual camera via `pyvirtualcam` |
| 3 | Timing in real time | live version of `timing.py`: hold/idle frames, drop silent frames, closed mouth when silent |
| 4 | Quality | mask feathering, color match, GFPGAN, head-turn fallback |
| 5 | Product | tray app, language picker, passthrough toggle, "AI-translated" label |

### Cloud GPU mode (for real time on a small laptop)

```
laptop: webcam + mic ──WebRTC──► rented GPU (24 GB): VAD → ASR → LLM → TTS → MuseTalk
laptop: virtual cam + virtual mic ◄──WebRTC── lip-synced video + translated audio
```

The laptop only captures and displays. Network adds roughly 50–150 ms, which is small next to
the ~2 s translation delay. Pick a GPU region close to you (for Tunisia, a European datacenter).
Use a provider with per-second or per-hour billing and stop the machine after each session.

## Running on AWS (with credits)

**Once, before anything else**
1. Service Quotas → Amazon EC2 → in your region, request **8** for both
   "Running On-Demand G and VT instances" and "All G and VT Spot Instance Requests".
   New accounts start at 0. Approval can take a day.
2. Billing → Budgets → create a budget with alerts at $25 / $50 / $75.
3. EC2 → Key pairs → create `rtdub-key` and download the `.pem` file.

**Launch**
- AMI: *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*
- Type: `g6.xlarge` (L4 24 GB, recommended) or `g4dn.xlarge` (T4 16 GB, cheaper)
- Storage: 100 GB gp3
- Security group: SSH (port 22) from **My IP** only
- Spot for development (Advanced details → Purchasing option → Spot), on-demand for demos

**Set up (one time, ~30–40 min).** From **PowerShell** on your Windows laptop:
```powershell
# 1. key permissions (Windows OpenSSH refuses keys that other users can read)
icacls "$HOME\Downloads\rtdub-key.pem" /inheritance:r /grant:r "$($env:USERNAME):R"

# 2. pack the project (code + test clips + voice sample, without outputs)
cd C:\Users\mhame\projects\lips_sync_translated_live
tar -a -c -f rt-dub.zip --exclude=outputs --exclude=__pycache__ --exclude=.deepeval rt-dub

# 3. upload and connect (replace <IP> with the instance's Public IPv4 address)
scp -i "$HOME\Downloads\rtdub-key.pem" rt-dub.zip ubuntu@<IP>:~
ssh -i "$HOME\Downloads\rtdub-key.pem" ubuntu@<IP>
```
Then **on the instance**:
```bash
sudo apt-get install -y unzip && unzip -q rt-dub.zip && cd rt-dub
tmux new -s setup                 # keeps running if SSH drops; reattach: tmux attach -t setup
bash scripts/setup_aws.sh         # installs everything, incl. MuseTalk + the rt-dub patch
```

**Each session**
```bash
# on the instance
conda activate rtdub && cd ~/rt-dub
python scripts/smoke_test.py --audio data/input/test_15s.mp4 --video data/input/test_5s.mp4 --config config_16gb.yaml
python scripts/dub_offline.py data/input/test_15s.mp4 --config config_16gb.yaml --out outputs/run1
exit
```
```powershell
# back on the laptop: download results
scp -i "$HOME\Downloads\rtdub-key.pem" ubuntu@<IP>:~/rt-dub/outputs/run1/final.mp4 .
scp -i "$HOME\Downloads\rtdub-key.pem" ubuntu@<IP>:~/rt-dub/outputs/smoke/lipsync_out.mp4 .
```
Then **stop** the instance in the EC2 console (not terminate, or you lose the setup).
The public IP changes after each stop/start.

**Safety net:** `setup_aws.sh` installs an auto-stop that shuts the instance down after
30 minutes with no SSH session and an idle GPU. Change it with
`sudo IDLE_MINUTES=60 bash scripts/install_autostop.sh`. While a long job runs with no SSH
open, GPU use keeps it alive.

## Responsible use

Clone only your own voice and face. Tell participants the stream is AI-translated
(Phase 5 adds an on-screen label), and check your meeting platform's and employer's rules.
