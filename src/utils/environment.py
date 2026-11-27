"""
Environment validation and health checks.

Ensures all required dependencies are installed and validates system capabilities.
"""

import importlib
import logging
import platform
import sys
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)


class EnvironmentValidationError(Exception):
    """Raised when environment validation fails."""


def check_python_version() -> bool:
    """Check if Python version is >= 3.10."""
    if sys.version_info < (3, 10):
        raise EnvironmentValidationError(
            f"Python 3.10+ required, found {sys.version_info.major}.{sys.version_info.minor}"
        )
    logger.info("Python version: %s", sys.version)
    return True


def check_dependencies() -> Dict[str, bool]:
    """
    Check if all required dependencies are installed.

    Returns
    -------
    dict
        Mapping of package name to availability status.
    """
    required_packages = [
        "torch",
        "transformers",
        "sentence_transformers",
        "datasets",
        "faiss",
        "evaluate",
        "jiwer",
        "gradio",
        "librosa",
        "soundfile",
        "numpy",
        "pandas",
    ]

    results = {}
    for package in required_packages:
        try:
            importlib.import_module(package.replace("-", "_"))
            results[package] = True
        except ImportError:
            results[package] = False
            logger.warning("Missing dependency: %s", package)

    missing = [pkg for pkg, status in results.items() if not status]
    if missing:
        raise EnvironmentValidationError(
            f"Missing dependencies: {', '.join(missing)}. Install with: pip install -r requirements.txt"
        )

    logger.info("All dependencies installed")
    return results


def check_device() -> Dict[str, str]:
    """
    Check available compute devices.

    Returns
    -------
    dict
        Device information.
    """
    info = {
        "platform": platform.system(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_count"] = str(torch.cuda.device_count())
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["mps_available"] = str(torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False)
    except ImportError:
        info["torch"] = "not installed"

    return info


def check_directories() -> bool:
    """
    Ensure required directories exist.

    Returns
    -------
    bool
        True if all directories exist or were created.
    """
    from config.settings import (
        DATA_DIR,
        OUTPUTS_DIR,
        INDEXES_DIR,
        RESULTS_DIR,
        TRANSCRIPTIONS_DIR,
        SUMMARIES_DIR,
        MODELS_DIR,
    )

    dirs = [DATA_DIR, OUTPUTS_DIR, INDEXES_DIR, RESULTS_DIR, TRANSCRIPTIONS_DIR, SUMMARIES_DIR, MODELS_DIR]

    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

    logger.info("All required directories exist")
    return True


def validate_environment(strict: bool = True) -> Dict:
    """
    Run full environment validation.

    Parameters
    ----------
    strict : bool
        If True, raise on validation errors. If False, return errors in result.

    Returns
    -------
    dict
        Validation results with device info and status.
    """
    results = {
        "status": "unknown",
        "errors": [],
        "warnings": [],
        "device_info": {},
    }

    # Python version
    try:
        check_python_version()
    except EnvironmentValidationError as e:
        if strict:
            raise
        results["errors"].append(str(e))

    # Dependencies
    try:
        dep_status = check_dependencies()
        results["dependencies"] = dep_status
    except EnvironmentValidationError as e:
        if strict:
            raise
        results["errors"].append(str(e))

    # Device info
    results["device_info"] = check_device()

    # Directories
    try:
        check_directories()
    except Exception as e:
        results["errors"].append(f"Directory check failed: {e}")

    # Overall status
    if not results["errors"]:
        results["status"] = "healthy"
    else:
        results["status"] = "unhealthy"

    return results


def print_environment_report() -> None:
    """Print a formatted environment report."""
    print("\n" + "=" * 60)
    print("ENVIRONMENT VALIDATION REPORT")
    print("=" * 60)

    try:
        results = validate_environment(strict=False)

        print("\n📊 Status:", results["status"].upper())
        print("\n💻 Device Info:")
        for key, value in results["device_info"].items():
            print(f"  {key}: {value}")

        if results.get("dependencies"):
            print("\n📦 Dependencies:")
            for pkg, status in results["dependencies"].items():
                symbol = "✅" if status else "❌"
                print(f"  {symbol} {pkg}")

        if results["errors"]:
            print("\n❌ Errors:")
            for err in results["errors"]:
                print(f"  • {err}")

        if results["warnings"]:
            print("\n⚠️  Warnings:")
            for warn in results["warnings"]:
                print(f"  • {warn}")

        print("\n" + "=" * 60)

    except Exception as e:
        print(f"\n❌ Validation failed: {e}")
        print("=" * 60)


if __name__ == "__main__":
    print_environment_report()
