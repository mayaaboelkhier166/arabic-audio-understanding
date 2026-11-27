#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$PROJECT_ROOT/.venv-wsl}"
LOCAL_DATASET="${1:-$PROJECT_ROOT/data/local/arabic_tts_eval_sample.csv}"
MAX_SAMPLES="${MAX_SAMPLES:-20}"
MODEL_ID="${MODEL_ID:-omniASR_LLM_Unlimited_1B_v2}"

if [[ ! -f "$LOCAL_DATASET" ]]; then
  echo "[ERROR] Dataset not found: $LOCAL_DATASET"
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[ERROR] Virtualenv not found: $VENV_DIR"
  echo "Run scripts/setup_omniasr_wsl.sh first."
  exit 1
fi

source "$VENV_DIR/bin/activate"

if [[ -d "/mnt/e/hf_cache/huggingface" ]]; then
  export HF_HOME="${HF_HOME:-/mnt/e/hf_cache/huggingface}"
  export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
fi

export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

cd "$PROJECT_ROOT"
python -m src.asr.evaluate_asr \
  --local-dataset "$LOCAL_DATASET" \
  --max-samples "$MAX_SAMPLES" \
  --models "$MODEL_ID"
