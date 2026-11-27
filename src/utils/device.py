"""
Device detection utility.

Centralises CPU / CUDA selection so every module uses the same logic.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)


def get_device(force: str | None = None) -> torch.device:
    """
    Return the best available torch device.

    Priority:
        1. ``force`` argument (if provided)
        2. ``DEVICE`` environment variable
        3. CUDA if available
        4. CPU fallback

    Parameters
    ----------
    force : str, optional
        Explicit device string, e.g. ``"cpu"`` or ``"cuda:0"``.

    Returns
    -------
    torch.device
    """
    if force:
        device_str = force
    elif os.getenv("DEVICE"):
        device_str = os.getenv("DEVICE")
    elif torch.cuda.is_available():
        device_str = "cuda"
    else:
        device_str = "cpu"

    device = torch.device(device_str)
    logger.info("Using device: %s", device)

    if device.type == "cuda":
        logger.info(
            "GPU: %s  |  Memory: %.1f GB",
            torch.cuda.get_device_name(device),
            torch.cuda.get_device_properties(device).total_mem / 1e9,
        )

    return device
