#!/usr/bin/env bash
# Install MuseTalk 1.5 in its own conda env (it pins torch 2.0.1 + mmcv 2.0.1), Linux / AWS.
# Run from the rt-dub folder. Clones into ../MuseTalk (matches the configs). Safe to re-run.
# Without conda (Kaggle, Colab): MUSETALK_VENV=/path/to/venv bash scripts/setup_musetalk.sh
#
# Includes every fix found while testing on Windows:
#  - pinned MuseTalk version + rt-dub patch (patches/musetalk_rtdub.patch):
#      * loads the UNet weights into RAM first (fits small GPUs)
#      * adds parsing_mode "lips" / "lips_wide" (keeps the real beard and chin)
#  - chumpy built without build isolation (its setup.py imports pip)
#  - weights downloaded file by file and checked; download_weights.sh is NOT used, because it
#    upgrades huggingface_hub past what MuseTalk's transformers accepts, and its multi-file
#    downloads silently skipped files
set -eo pipefail   # no -u: conda activate scripts use unset vars

RTDUB_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MUSETALK_COMMIT=c7513c27150a86d8c11222a5058940269fd06196
PATCH="$RTDUB_DIR/patches/musetalk_rtdub.patch"

cd "$RTDUB_DIR/.."
[ -d MuseTalk ] || git clone https://github.com/TMElyralab/MuseTalk.git
cd MuseTalk
if ! git apply --reverse --check "$PATCH" 2>/dev/null; then   # patch not applied yet
  git checkout -q "$MUSETALK_COMMIT"
  git apply "$PATCH"
  echo "Applied rt-dub patch to MuseTalk $MUSETALK_COMMIT"
else
  echo "rt-dub patch already applied"
fi

if [ -n "${MUSETALK_VENV:-}" ]; then
  # No conda (e.g. Kaggle, Colab): a Python 3.10 virtualenv made with uv.
  command -v uv >/dev/null || pip install -q uv
  [ -x "$MUSETALK_VENV/bin/python" ] || uv venv --python 3.10 --seed "$MUSETALK_VENV"
  export VIRTUAL_ENV="$MUSETALK_VENV"
  export PATH="$MUSETALK_VENV/bin:$PATH"
  echo "Using virtualenv $MUSETALK_VENV"
else
  eval "$(conda shell.bash hook)"
  conda env list | grep -q '^MuseTalk ' || conda create -y -q -n MuseTalk python=3.10
  conda activate MuseTalk
fi

pip install -q torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -q --upgrade pip "setuptools<70" wheel
pip install -q chumpy --no-build-isolation
pip install -q -r requirements.txt
pip install -q --no-cache-dir -U openmim
mim install mmengine
mim install "mmcv==2.0.1"
mim install "mmdet==3.1.0"
mim install "mmpose==1.1.0"
# keep the hub version MuseTalk's transformers (4.39) accepts
pip install -q "huggingface_hub>=0.25,<1.0"

echo "Downloading MuseTalk weights (v1.5 only, ~5.5 GB)..."
python - <<'EOF'
import os
from huggingface_hub import hf_hub_download

FILES = [  # (repo, file in repo, local folder, local name)
    ("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "models", None),
    ("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "models", None),
    ("stabilityai/sd-vae-ft-mse", "config.json", "models/sd-vae", None),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.bin", "models/sd-vae", None),
    ("openai/whisper-tiny", "config.json", "models/whisper", None),
    ("openai/whisper-tiny", "pytorch_model.bin", "models/whisper", None),
    ("openai/whisper-tiny", "preprocessor_config.json", "models/whisper", None),
    ("yzd-v/DWPose", "dw-ll_ucoco_384.pth", "models/dwpose", None),
    ("ByteDance/LatentSync", "latentsync_syncnet.pt", "models/syncnet", None),
    ("ManyOtherFunctions/face-parse-bisent", "79999_iter.pth", "models/face-parse-bisent", None),
    ("ManyOtherFunctions/face-parse-bisent", "resnet18-5c106cde.pth", "models/face-parse-bisent", None),
]
missing = []
for repo, name, folder, _ in FILES:
    target = os.path.join(folder, name)
    if os.path.isfile(target) and os.path.getsize(target) > 0:
        continue
    print("  downloading", repo, name)
    try:
        hf_hub_download(repo_id=repo, filename=name, local_dir=folder)
    except Exception as e:
        print("  !! failed:", e)
    if not os.path.isfile(target):
        missing.append(target)
if missing:
    raise SystemExit("Missing weight files (re-run this script):\n  " + "\n  ".join(missing))
print("All MuseTalk weights present.")
EOF

python - <<'EOF'
import torch, transformers, huggingface_hub
print("MuseTalk env: torch", torch.__version__, "| transformers", transformers.__version__,
      "| hub", huggingface_hub.__version__, "| cuda", torch.cuda.is_available())
EOF
echo "MuseTalk ready. Python: $(which python)"
