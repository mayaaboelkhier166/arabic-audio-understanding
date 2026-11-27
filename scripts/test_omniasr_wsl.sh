#!/usr/bin/env bash
source "$HOME/.venv-wsl-omniasr/bin/activate"
python -c "from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline; print('OMNIASR_IMPORT_OK')"
