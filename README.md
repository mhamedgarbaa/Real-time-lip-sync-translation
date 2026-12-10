# Real-Time Lip-Sync Translation

**Speak your language in a video meeting. Everyone else hears you in theirs — in your own voice, with your lips moving to the new words.**

Live speech translation already exists in Meet and Zoom, but the voice and the face don't match: people
hear French while watching you speak English. This project closes that gap. It translates what you say,
speaks it in a clone of your voice, and redraws only your mouth on your real video so it matches the
translated speech.

Everything runs on **open-source models** that you can host yourself, from a 4 GB laptop GPU (offline
tests) to a single cloud GPU (real time).

> **Status: Phase 0 — working offline prototype.** The full pipeline runs end to end on a recorded clip.
> The real-time version is the next milestone. See [Roadmap](#roadmap).

---

## How it works

```mermaid
flowchart LR
    A[Your voice] --> B[Speech detection<br/>Silero VAD]
    B --> C[Transcription<br/>Whisper]
    C --> D[Translation<br/>Qwen3 / Marian]
    D --> E[Your cloned voice<br/>Qwen3-TTS]
    E --> F[Timing<br/>fit to your speech]
    V[Your video] --> G
    F --> G[Lip sync<br/>MuseTalk + rt-dub patch]
    G --> H[Translated video]
```

1. **Speech detection** splits your speech into phrases.
2. **Transcription** turns each phrase into text.
3. **Translation** translates phrase by phrase, keeping the previous sentences as context.
4. **Voice cloning** speaks the translation in your voice, from a 10-second sample.
5. **Timing** places each translated phrase where you said the original. If it runs longer, it's sped up
   slightly or the video holds a frame, so audio and video never drift apart.
6. **Lip sync** regenerates the mouth area of every frame to match the new audio, and blends it back
   into your real video.

## What makes it different

- **Your real face, not an avatar.** Only the mouth changes; your expressions, gestures and background stay real.
- **Your own voice** in the target language.
- **Self-hostable and open source.** No per-minute API fees: about **$0.013 per minute** on one cloud
  GPU, versus several dollars per minute for hosted lip-sync APIs.
- **Built for meetings.** The goal is a virtual camera and microphone that work in Zoom, Meet and Teams.

## Results so far

| Stage | Laptop (RTX 3050, 4 GB) |
|---|---|
| Speech detection, transcription, translation, voice clone | ✅ working |
| Lip sync (MuseTalk, fp16) | ✅ working — about 2 min per 5 s of video (offline only on this GPU) |

Improvements made to MuseTalk (in [`patches/musetalk_rtdub.patch`](patches/musetalk_rtdub.patch)):

- **`lips` blending mode** — replaces only the mouth and keeps your real beard, chin and cheeks.
  MuseTalk's default (`jaw`) repaints the whole lower face and blurs facial hair. Compared side by side
  on the same clip, `lips` was clearly closest to the original.
- **Face-box stabilisation** (`smooth_window`, `fixed_bbox`) — the detected face box was changing size
  by up to ~30% between frames, which makes the mouth shake and "breathe". The box is now smoothed and
  kept at a constant size.
- **Low-memory loading** — model weights load into RAM before the GPU, so lip sync fits on a 4 GB card.

Known limits today: the mouth is softer than the rest of the face (MuseTalk works at 256×256), and
personal details inside the mouth, such as braces, are not reproduced.

## Models

| Stage | Model | License |
|---|---|---|
| Speech detection | [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| Transcription | [Whisper](https://github.com/openai/whisper) via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | MIT |
| Translation | [Qwen3](https://github.com/QwenLM/Qwen3) via Ollama, or [Marian / opus-mt](https://huggingface.co/Helsinki-NLP) | Apache 2.0 / CC-BY 4.0 |
| Voice cloning | [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | Apache 2.0 |
| Lip sync | [MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk) | MIT |

Qwen3-TTS currently speaks 10 languages (English, French, German, Spanish, Italian, Portuguese, Russian,
Chinese, Japanese, Korean). Check each model's license before commercial use.

## Quick start

> Full instructions, including Windows and AWS, are in **[docs/SETUP.md](docs/SETUP.md)**.
>
> **No GPU?** Run the whole pipeline free on Kaggle's T4 GPUs with
> [`kaggle/rt_dub_kaggle.ipynb`](kaggle/rt_dub_kaggle.ipynb): import it into Kaggle, add your clips as a private dataset, Run All.

**Requirements:** an NVIDIA GPU (4 GB for offline tests, 16–24 GB for real time), FFmpeg, Conda, and
[Ollama](https://ollama.com) if you use Qwen3 for translation.

```bash
git clone https://github.com/mhamedgarbaa/Real-time-lip-sync-translation.git
cd Real-time-lip-sync-translation

# main environment (install the CUDA build of PyTorch first: https://pytorch.org/get-started/locally/)
conda create -n rtdub python=3.12 -y && conda activate rtdub
pip install torch torchaudio
pip install -r requirements.txt

# MuseTalk in its own environment, with the rt-dub patch (Linux)
bash scripts/setup_musetalk.sh
```

Add your own files (they are git-ignored and never uploaded):

```
data/reference/my_voice.wav   10–15 s of you speaking clearly (voice sample)
data/input/test_15s.mp4       a short clip of you talking, face to camera
data/input/test_5s.mp4        a 5 s clip for the lip-sync test
```

Run each stage and get a PASS/FAIL report:

```bash
python scripts/smoke_test.py --audio data/input/test_15s.mp4 --video data/input/test_5s.mp4 --config config_en.yaml
```

Dub a full clip:

```bash
python scripts/dub_offline.py data/input/test_15s.mp4 --config config_en.yaml --out outputs/run1
```

Compare lip-sync settings side by side:

```bash
python scripts/tune_lipsync.py --config config_en.yaml --presets jaw_default lips lips_smooth5
```

### Configurations

| File | For |
|---|---|
| `config_en.yaml` | 4 GB laptop GPU, English → French |
| `config_16gb.yaml` | Cloud GPU (AWS g6.xlarge / g4dn.xlarge), larger models |
| `config_kaggle.yaml` | Kaggle free T4 GPUs (used by the Kaggle notebook) |
| `config_4gb.yaml`, `config.yaml` | Arabic source language (small / large GPU) |

## Project structure

```
rtdub/                 pipeline modules: vad, asr, translate, tts, timing, lipsync
scripts/
  smoke_test.py        test each stage separately (PASS/FAIL, time, GPU memory)
  dub_offline.py       full pipeline on a recorded clip
  tune_lipsync.py      compare lip-sync settings in one image
  benchmark_asr.py     transcription accuracy on your own recordings
  setup_aws.sh         one-command setup for an AWS GPU instance
  setup_musetalk.sh    MuseTalk install + patch + weights
patches/               rt-dub changes to MuseTalk
tests/                 tests that run without a GPU
kaggle/                notebook to run everything free on Kaggle
docs/SETUP.md          detailed setup: Windows, low-memory GPUs, AWS
```

## Roadmap

- [x] **Phase 0** — offline pipeline, per-stage tests, lip-sync quality tuning
- [ ] Run on a cloud GPU (AWS) — setup scripts ready
- [ ] Better lip-sync quality — colour matching, head-turn fallback, mouth restoration (GFPGAN),
      1080p input, and **training MuseTalk on each user's own face**
- [ ] **Phase 1** — streaming audio: live translation to a virtual microphone
- [ ] **Phase 2** — real-time lip sync to a virtual camera
- [ ] Multilingual voice (more TTS languages, Arabic output), automatic language detection
- [ ] **Product** — desktop app for Zoom / Meet / Teams, accounts, billing

## Responsible use

This project generates a realistic copy of a person's face and voice. Use it only with **your own**
face and voice, or with the explicit consent of the person shown. When used in a meeting, tell the
other participants that the video and audio are AI-translated; a visible label is planned for the
product. Do not use it to impersonate anyone.

## Acknowledgements

Built on the work of the teams behind [MuseTalk](https://github.com/TMElyralab/MuseTalk) (Tencent Lyra
Lab), [Qwen3 and Qwen3-TTS](https://github.com/QwenLM) (Alibaba), [Whisper](https://github.com/openai/whisper)
(OpenAI), [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[Silero VAD](https://github.com/snakers4/silero-vad) and [Helsinki-NLP opus-mt](https://huggingface.co/Helsinki-NLP).

---

Author: [Mhamed Garbaa](https://github.com/mhamedgarbaa)
