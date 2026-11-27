#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# Use Linux-native filesystem for venv (avoids pip breakage on /mnt/ Windows FS)
VENV_DIR="${VENV_DIR:-$HOME/.venv-wsl-omniasr}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] Python binary not found: $PYTHON_BIN"
  echo "Install Python 3.10+ in WSL, then rerun."
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[WARN] ffmpeg not found in WSL PATH."
  echo "Install with: sudo apt update && sudo apt install -y ffmpeg"
fi

echo "[INFO] Project root: $PROJECT_ROOT"
echo "[INFO] Creating virtualenv: $VENV_DIR"
"$PYTHON_BIN" -m venv "$VENV_DIR"

source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip

# Install CPU-only PyTorch (much smaller than CUDA variant)
echo "[INFO] Installing PyTorch CPU-only"
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# Install torchaudio CPU-only (required by omnilingual-asr)
echo "[INFO] Installing torchaudio CPU-only"
pip install torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# Install fairseq2 CPU variant from FAIR's package repo
echo "[INFO] Installing fairseq2 + fairseq2n (CPU variant)"
pip install fairseq2==0.6 fairseq2n==0.6 \
  --extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cpu \
  --force-reinstall --no-deps

# Install fairseq2 Python dependencies (skipped by --no-deps above)
echo "[INFO] Installing fairseq2 Python dependencies"
pip install blobfile importlib-metadata importlib-resources mypy-extensions \
  packaging psutil rich ruamel.yaml sacrebleu safetensors tiktoken torcheval \
  tqdm typing-extensions

# Install omnilingual-asr (will use existing torch/fairseq2)
echo "[INFO] Installing omnilingual-asr"
pip install omnilingual-asr

# Install soundfile for the WSL bridge
echo "[INFO] Installing soundfile"
pip install soundfile

HF_DEFAULT="/mnt/e/hf_cache/huggingface"
if [[ -d "/mnt/e" ]]; then
  echo "[INFO] Suggested cache exports:"
  echo "export HF_HOME=\"$HF_DEFAULT\""
  echo "export HUGGINGFACE_HUB_CACHE=\"$HF_DEFAULT/hub\""
  echo "export TRANSFORMERS_CACHE=\"$HF_DEFAULT/hub\""
fi

echo "[OK] OmniASR WSL environment is ready."
