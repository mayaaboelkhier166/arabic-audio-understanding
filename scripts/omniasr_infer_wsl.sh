#!/usr/bin/env bash
# OmniASR inference bridge for WSL.
# Called from Windows via: wsl -d Ubuntu-24.04 -- bash scripts/omniasr_infer_wsl.sh <wav_path> <lang> <model_id>
# Prints transcription text to stdout.

set -euo pipefail

AUDIO_PATH="${1:?Usage: $0 <wav_path> <lang_code> <model_id>}"
LANG_CODE="${2:-arb_Arab}"
MODEL_ID="${3:-omnilingual_asr_llm_1b}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$HOME/.venv-wsl-omniasr}"

# HuggingFace cache on Windows drive (avoids re-downloading models)
export HF_HOME="${HF_HOME:-/mnt/e/hf_cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"

if [[ ! -d "$VENV_DIR" ]]; then
    echo "[ERROR] WSL virtualenv not found: $VENV_DIR" >&2
    echo "Run scripts/setup_omniasr_wsl.ps1 first." >&2
    exit 1
fi

source "$VENV_DIR/bin/activate"

python -c "
import sys
audio_path = sys.argv[1]
lang_code = sys.argv[2]
model_id = sys.argv[3]

from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
try:
    pipeline = ASRInferencePipeline(model_card=model_id)
except Exception as exc:
    # On 'unknown model' errors, enumerate the YAML asset cards shipped
    # with omnilingual_asr (and fairseq2 under the asset path) so the
    # user can pick a real card name without guessing.  This works
    # across fairseq2 versions because we read files from disk, not the
    # (volatile) Python registry API.
    msg = str(exc)
    print(f'[OmniASR-WSL] Could not load model card {model_id!r}: {msg}', file=sys.stderr)

    import os
    import importlib
    found = set()
    for pkg_name in ('omnilingual_asr', 'fairseq2'):
        try:
            mod = importlib.import_module(pkg_name)
            pkg_root = os.path.dirname(mod.__file__)
        except Exception:
            continue
        for root, _, files in os.walk(pkg_root):
            for f in files:
                if f.endswith('.yaml'):
                    name = os.path.splitext(f)[0]
                    if 'omni' in name.lower() or 'asr' in name.lower():
                        found.add(name)
    if found:
        print('[OmniASR-WSL] Card YAML files found in your install:', file=sys.stderr)
        for c in sorted(found)[:40]:
            print(f'  - {c}', file=sys.stderr)
    else:
        print('[OmniASR-WSL] No OmniASR card YAMLs found — your omnilingual_asr install may be incomplete.', file=sys.stderr)
    sys.exit(2)

result = pipeline.transcribe(audio_path, lang=[lang_code])
text = result[0] if result else ''
print(text.strip())
" "$AUDIO_PATH" "$LANG_CODE" "$MODEL_ID"
