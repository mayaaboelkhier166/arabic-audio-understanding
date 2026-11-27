"""
Pre-cache all HuggingFace models used in the project.

Running this script once downloads model weights so that subsequent
inference / fine-tuning calls work offline.
"""

import argparse
import logging

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── Model registry ───────────────────────────────────────────────────────────
MODELS = {
    # ASR
    "whisper-small-ar": {
        "id": "ayoubkirouane/whisper-small-ar",
        "type": "whisper",
    },
    "whisper-large-v3": {
        "id": "openai/whisper-large-v3",
        "type": "whisper",
    },
    "wav2vec2-xlsr-ar": {
        "id": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
        "type": "wav2vec2",
    },
    # Summarization
    "arat5": {
        "id": "malmarjeh/t5-arabic-text-summarization",
        "type": "seq2seq",
    },
    "mt5-ar": {
        "id": "ahmed0189/mT5-Arabic-text-summarization",
        "type": "seq2seq",
    },
    "arabart": {
        "id": "abdalrahmanshahrour/arabartsummarization",
        "type": "seq2seq",
    },
    # Embeddings
    "labse": {
        "id": "sentence-transformers/LaBSE",
        "type": "sentence-transformer",
    },
    "aragemma": {
        "id": "Omartificial-Intelligence-Space/AraGemma-Embedding-300m",
        "type": "sentence-transformer",
    },
    "mpnet": {
        "id": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "type": "sentence-transformer",
    },
    # OmniASR (Meta AI)
    "omniasr-1b": {
        "id": "omniASR_LLM_Unlimited_1B_v2",
        "type": "omniasr",
    },
}


def download_model(key: str) -> None:
    """Download and cache a single model."""
    info = MODELS[key]
    model_id = info["id"]
    model_type = info["type"]
    logger.info("Downloading %s  (%s) …", key, model_id)

    try:
        if model_type == "whisper":
            WhisperProcessor.from_pretrained(model_id)
            WhisperForConditionalGeneration.from_pretrained(model_id)
        elif model_type == "wav2vec2":
            Wav2Vec2Processor.from_pretrained(model_id)
            Wav2Vec2ForCTC.from_pretrained(model_id)
        elif model_type == "seq2seq":
            AutoTokenizer.from_pretrained(model_id)
            AutoModelForSeq2SeqLM.from_pretrained(model_id)
        elif model_type == "sentence-transformer":
            SentenceTransformer(model_id)
        elif model_type == "omniasr":
            # OmniASR auto-downloads on first pipeline init via fairseq2
            from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
            ASRInferencePipeline(model_card=model_id)
        else:
            logger.warning("Unknown model type: %s", model_type)
            return

        logger.info("  ✓ %s cached successfully", key)
    except Exception as exc:
        logger.error("  ✗ %s failed: %s", key, exc)


def main():
    parser = argparse.ArgumentParser(description="Pre-cache HuggingFace models")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()) + ["all"],
        default=["all"],
        help="Which models to download (default: all)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    keys = list(MODELS.keys()) if "all" in args.models else args.models
    for key in keys:
        download_model(key)

    logger.info("All model downloads complete.")


if __name__ == "__main__":
    main()
