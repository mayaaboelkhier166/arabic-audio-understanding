"""
Logging configuration for the Arabic Audio Understanding system.

Usage:
    from config.logging_config import setup_logging
    setup_logging()  # Call once at startup
"""

import logging
import os
import sys
from pathlib import Path


def setup_logging(
    level: str | None = None,
    log_file: str | None = None,
    fmt: str = "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
    datefmt: str = "%Y-%m-%d %H:%M:%S",
) -> None:
    """
    Configure root logger with console (+ optional file) handlers.

    Parameters
    ----------
    level : str, optional
        Logging level name (DEBUG, INFO, …). Defaults to env ``LOG_LEVEL``
        or ``INFO``.
    log_file : str, optional
        If given, logs are also written to this file.
    fmt : str
        Log format string.
    datefmt : str
        Date format string.
    """
    level = level or os.getenv("LOG_LEVEL", "INFO")
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_path), encoding="utf-8"))

    logging.basicConfig(
        level=numeric_level,
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )

    # Quiet noisy third-party loggers
    for noisy in ("transformers", "datasets", "urllib3", "httpx", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger(__name__).debug("Logging initialised at level %s", level)
