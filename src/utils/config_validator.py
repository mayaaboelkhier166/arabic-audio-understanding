"""
Configuration validation utilities.

Ensures model IDs are valid, paths are writable, and hyperparameters are sensible.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import huggingface_hub

from config.settings import ASRConfig, EmbeddingConfig, SummarizationConfig

logger = logging.getLogger(__name__)


class ConfigValidationError(Exception):
    """Raised when configuration validation fails."""


def validate_model_id(model_id: str, task: str = "general") -> bool:
    """
    Validate that a model ID exists on Hugging Face Hub.

    Parameters
    ----------
    model_id : str
        Hugging Face model ID.
    task : str
        Task description for logging.

    Returns
    -------
    bool
        True if valid.
    """
    try:
        info = huggingface_hub.model_info(model_id)
        logger.info("✓ Model '%s' exists (%s)", model_id, task)
        return True
    except Exception as e:
        raise ConfigValidationError(
            f"Model '{model_id}' not found on Hugging Face Hub (task: {task}): {e}"
        )


def validate_asr_config(config: ASRConfig) -> Dict[str, bool]:
    """
    Validate ASR configuration.

    Parameters
    ----------
    config : ASRConfig

    Returns
    -------
    dict
        Validation results.
    """
    results = {}

    # Validate default model
    try:
        validate_model_id(config.default_model, "ASR")
        results["default_model"] = True
    except ConfigValidationError as e:
        logger.error("ASR config error: %s", e)
        results["default_model"] = False

    # Validate sample rate
    if config.sample_rate not in [16000, 22050, 44100, 48000]:
        logger.warning("Unusual sample rate: %d Hz", config.sample_rate)
        results["sample_rate"] = False
    else:
        results["sample_rate"] = True

    # Validate LoRA parameters
    if config.lora_r <= 0 or config.lora_r > 128:
        logger.error("Invalid lora_r: %d (must be 1-128)", config.lora_r)
        results["lora_r"] = False
    else:
        results["lora_r"] = True

    if config.learning_rate <= 0 or config.learning_rate > 1e-2:
        logger.warning("Unusual learning rate: %g", config.learning_rate)
        results["learning_rate"] = False
    else:
        results["learning_rate"] = True

    return results


def validate_summarization_config(config: SummarizationConfig) -> Dict[str, bool]:
    """
    Validate summarization configuration.

    Parameters
    ----------
    config : SummarizationConfig

    Returns
    -------
    dict
        Validation results.
    """
    results = {}

    # Validate default model
    try:
        validate_model_id(config.default_model, "summarization")
        results["default_model"] = True
    except ConfigValidationError as e:
        logger.error("Summarization config error: %s", e)
        results["default_model"] = False

    # Validate generation parameters
    if config.max_input_length <= 0 or config.max_input_length > 8192:
        logger.error("Invalid max_input_length: %d", config.max_input_length)
        results["max_input_length"] = False
    else:
        results["max_input_length"] = True

    if config.max_output_length <= 0 or config.max_output_length > config.max_input_length:
        logger.error("Invalid max_output_length: %d", config.max_output_length)
        results["max_output_length"] = False
    else:
        results["max_output_length"] = True

    if config.num_beams < 1:
        logger.error("Invalid num_beams: %d", config.num_beams)
        results["num_beams"] = False
    else:
        results["num_beams"] = True

    return results


def validate_embedding_config(config: EmbeddingConfig) -> Dict[str, bool]:
    """
    Validate embedding configuration.

    Parameters
    ----------
    config : EmbeddingConfig

    Returns
    -------
    dict
        Validation results.
    """
    results = {}

    # Validate default model
    try:
        validate_model_id(config.default_model, "embeddings")
        results["default_model"] = True
    except ConfigValidationError as e:
        logger.error("Embedding config error: %s", e)
        results["default_model"] = False

    # Validate dimension mapping
    if config.default_model not in config.MODEL_DIMS:
        logger.error("Model '%s' not in MODEL_DIMS mapping", config.default_model)
        results["model_dim_mapping"] = False
    else:
        results["model_dim_mapping"] = True

    # Validate batch size
    if config.batch_size <= 0 or config.batch_size > 512:
        logger.warning("Unusual batch_size: %d", config.batch_size)
        results["batch_size"] = False
    else:
        results["batch_size"] = True

    return results


def validate_paths() -> Dict[str, bool]:
    """
    Validate that output directories are writable.

    Returns
    -------
    dict
        Validation results.
    """
    from config.settings import (
        DATA_DIR,
        INDEXES_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        RESULTS_DIR,
        SUMMARIES_DIR,
        TRANSCRIPTIONS_DIR,
    )

    results = {}
    dirs = {
        "data": DATA_DIR,
        "outputs": OUTPUTS_DIR,
        "models": MODELS_DIR,
        "indexes": INDEXES_DIR,
        "results": RESULTS_DIR,
        "transcriptions": TRANSCRIPTIONS_DIR,
        "summaries": SUMMARIES_DIR,
    }

    for name, path in dirs.items():
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            # Test writability
            test_file = Path(path) / ".write_test"
            test_file.touch()
            test_file.unlink()
            results[name] = True
        except Exception as e:
            logger.error("Directory '%s' (%s) not writable: %s", name, path, e)
            results[name] = False

    return results


def validate_all_configs(strict: bool = True) -> Dict:
    """
    Validate all configurations.

    Parameters
    ----------
    strict : bool
        If True, raise on validation errors.

    Returns
    -------
    dict
        Validation results.
    """
    results = {
        "status": "unknown",
        "errors": [],
        "asr": {},
        "summarization": {},
        "embeddings": {},
        "paths": {},
    }

    # ASR
    try:
        results["asr"] = validate_asr_config(ASRConfig())
    except Exception as e:
        results["errors"].append(f"ASR validation: {e}")

    # Summarization
    try:
        results["summarization"] = validate_summarization_config(SummarizationConfig())
    except Exception as e:
        results["errors"].append(f"Summarization validation: {e}")

    # Embeddings
    try:
        results["embeddings"] = validate_embedding_config(EmbeddingConfig())
    except Exception as e:
        results["errors"].append(f"Embeddings validation: {e}")

    # Paths
    try:
        results["paths"] = validate_paths()
    except Exception as e:
        results["errors"].append(f"Path validation: {e}")

    # Overall status
    all_valid = all(
        all(results[section].values())
        for section in ["asr", "summarization", "embeddings", "paths"]
    )

    if not results["errors"] and all_valid:
        results["status"] = "valid"
    else:
        results["status"] = "invalid"
        if strict:
            raise ConfigValidationError(
                f"Configuration validation failed. Errors: {results['errors']}"
            )

    return results


def print_config_report() -> None:
    """Print a formatted configuration report."""
    print("\n" + "=" * 60)
    print("CONFIGURATION VALIDATION REPORT")
    print("=" * 60)

    try:
        results = validate_all_configs(strict=False)

        print("\n📊 Status:", results["status"].upper())

        if results["errors"]:
            print("\n❌ Errors:")
            for err in results["errors"]:
                print(f"  • {err}")

        print("\n🎤 ASR Config:")
        for key, status in results["asr"].items():
            symbol = "✅" if status else "❌"
            print(f"  {symbol} {key}")

        print("\n📝 Summarization Config:")
        for key, status in results["summarization"].items():
            symbol = "✅" if status else "❌"
            print(f"  {symbol} {key}")

        print("\n🔢 Embedding Config:")
        for key, status in results["embeddings"].items():
            symbol = "✅" if status else "❌"
            print(f"  {symbol} {key}")

        print("\n📁 Paths:")
        for key, status in results["paths"].items():
            symbol = "✅" if status else "❌"
            print(f"  {symbol} {key}")

        print("\n" + "=" * 60)

    except Exception as e:
        print(f"\n❌ Validation failed: {e}")
        print("=" * 60)


if __name__ == "__main__":
    print_config_report()
