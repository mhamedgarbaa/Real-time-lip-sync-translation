#!/usr/bin/env bash
# One-command setup for a fresh AWS GPU instance (g6.xlarge or g4dn.xlarge).
#
# AMI: "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)" — NVIDIA driver preinstalled.
# Usage, on the instance, from the rt-dub folder:
#     bash scripts/setup_aws.sh
# Optional: export HF_TOKEN=hf_xxx first if a Hugging Face model asks you to accept its terms.
#
# Takes ~20-30 min (mostly downloads). Safe to re-run: finished steps are skipped.
set -eo pipefail   # no -u: conda activate scripts use unset vars

RTDUB_DIR="$(cd "$(dirname "$0")/.." && pwd)"
log() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }

log "1/7 GPU check"
if ! nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi failed. Use the 'Deep Learning Base OSS Nvidia Driver GPU AMI' and a GPU instance."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv

log "2/7 System packages"
sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg git git-lfs build-essential tmux htop >/dev/null

log "3/7 Miniconda"
if [ ! -d "$HOME/miniconda3" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
  "$HOME/miniconda3/bin/conda" init bash >/dev/null
fi
eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
conda config --set always_yes yes >/dev/null
# accept Anaconda channel terms non-interactively (needed on recent conda)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true

log "4/7 Main env (rtdub)"
if ! conda env list | grep -q '^rtdub '; then
  conda create -n rtdub python=3.12 -q
fi
conda activate rtdub
# torch is not in requirements.txt (on Windows plain PyPI gives a CPU build). On Linux the PyPI
# wheel is the CUDA build; the Deep Learning AMI's driver is new enough for it.
pip install -q torch torchaudio
pip install -q -r "$RTDUB_DIR/requirements.txt"
conda deactivate

log "5/7 MuseTalk env"
(cd "$RTDUB_DIR" && bash scripts/setup_musetalk.sh)   # re-run safe: skips finished steps
# quick check that this torch build supports the GPU
"$HOME/miniconda3/envs/MuseTalk/bin/python" - <<'EOF'
import torch
x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
print("MuseTalk torch", torch.__version__, "on", torch.cuda.get_device_name(0), "OK:", (x @ x).shape)
EOF

log "6/7 Ollama + translation model"
if ! command -v ollama >/dev/null; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
sudo systemctl enable --now ollama >/dev/null 2>&1 || true
sleep 3
ollama pull qwen3:4b

log "7/7 Pre-download speech models (so the first run doesn't wait)"
conda activate rtdub
python - <<'EOF2'
import os
from huggingface_hub import snapshot_download, login
if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])
for repo in ["Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
             "Qwen/Qwen3-TTS-Tokenizer-12Hz", "Helsinki-NLP/opus-mt-en-fr"]:
    print("  downloading", repo)
    snapshot_download(repo)
EOF2
# Arabic ASR (only if you test Arabic input; may need HF_TOKEN):
#   huggingface-cli download CohereLabs/cohere-transcribe-arabic-07-2026
python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3-turbo', device='cpu', compute_type='int8')" >/dev/null
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('rtdub env: torch', torch.__version__, 'on', torch.cuda.get_device_name(0))"
conda deactivate

log "Idle auto-stop"
sudo bash "$RTDUB_DIR/scripts/install_autostop.sh"

log "Done"
cat <<EOF
Next:
  conda activate rtdub
  cd $RTDUB_DIR
  python tests/test_timing.py
  python scripts/smoke_test.py --audio data/input/test_15s.mp4 --video data/input/test_5s.mp4 --config config_16gb.yaml
  python scripts/dub_offline.py data/input/test_15s.mp4 --config config_16gb.yaml --out outputs/run1

This instance stops itself after 30 min with no SSH session and an idle GPU.
EOF
