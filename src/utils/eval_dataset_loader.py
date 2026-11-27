"""
Shared helper for evaluation scripts: prefer locally-saved HuggingFace
datasets (under ``data/raw/<name>/<split>/``) over re-downloading from
the Hub.

We previously downloaded snapshots of MASC, XL-Sum Arabic, ARCD, and
(when accepted) Common Voice into ``data/raw/`` via
``data/download_datasets.py``.  Those directories contain Arrow shards
plus ``dataset_info.json`` / ``state.json`` — the format produced by
``Dataset.save_to_disk``.  Use this helper at the top of every eval
script so we (a) work fully offline, (b) never re-download a 5 GB
dataset because of an HF Hub naming change, and (c) survive when the
Hub-side dataset is gated or has been renamed.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# data/raw lives next to this file at: <repo>/data/raw
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_RAW_DIR = _REPO_ROOT / "data" / "raw"


def _local_split_dir(name: str, split: str) -> Path:
    """Resolve ``data/raw/<name>/<split>/`` (case-insensitive on the name)."""
    base = _LOCAL_RAW_DIR / name
    if not base.is_dir():
        # Try lowercase match (HF names like 'csebuetnlp/xlsum' get stored as 'xlsum').
        for child in _LOCAL_RAW_DIR.iterdir() if _LOCAL_RAW_DIR.is_dir() else []:
            if child.is_dir() and child.name.lower() == name.lower():
                base = child
                break
    return base / split


def load_local_dataset(
    name: str,
    split: str = "test",
    fallback_split: Optional[str] = None,
) -> Optional[Any]:
    """
    Load ``data/raw/<name>/<split>/`` via ``datasets.load_from_disk``.

    Returns the Dataset on success, or ``None`` if the directory doesn't
    exist or fails to load.  Falls through to ``fallback_split`` when the
    requested split is missing (e.g. MASC ships only ``train``).
    """
    from datasets import load_from_disk

    candidate = _local_split_dir(name, split)
    if not candidate.exists() and fallback_split:
        alt = _local_split_dir(name, fallback_split)
        if alt.exists():
            logger.info(
                "Local dataset '%s/%s' not found; using local fallback split '%s'.",
                name, split, fallback_split,
            )
            candidate = alt

    if not candidate.exists():
        return None

    try:
        ds = load_from_disk(str(candidate))
        logger.info(
            "✓ Loaded local dataset: %s/%s (%d samples) from %s",
            name, split, len(ds), candidate,
        )
        return ds
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local dataset at %s exists but failed to load: %s", candidate, exc)
        return None


def load_dataset_local_first(
    hub_id: str,
    *,
    local_name: Optional[str] = None,
    split: str = "test",
    fallback_split: Optional[str] = None,
    config_name: Optional[str] = None,
    hub_kwargs: Optional[dict] = None,
) -> Optional[Any]:
    """
    Load a dataset, preferring the local copy.

    Parameters
    ----------
    hub_id : str
        The HuggingFace Hub repo id (e.g. ``"csebuetnlp/xlsum"``).
        Used only when no local copy is found.
    local_name : str, optional
        Folder name under ``data/raw/``.  Defaults to the basename of
        ``hub_id`` (e.g. ``"xlsum"`` for ``"csebuetnlp/xlsum"``).
    split : str
        Dataset split.
    fallback_split : str, optional
        Local-only fallback if the requested split isn't on disk.
    config_name : str, optional
        Hub ``name=`` argument (e.g. ``"arabic"`` for XL-Sum).
    hub_kwargs : dict, optional
        Extra kwargs passed to ``datasets.load_dataset``.

    Returns
    -------
    Dataset or ``None`` if both local and Hub paths fail.  Callers
    should treat ``None`` as "no data — skip this eval".
    """
    name = local_name or hub_id.split("/")[-1]

    # 1. Local copy first.
    local = load_local_dataset(name, split=split, fallback_split=fallback_split)
    if local is not None:
        return local

    # 2. Fall back to Hub.
    from datasets import load_dataset

    kwargs = dict(hub_kwargs or {})
    kwargs.setdefault("split", split)
    if "token" not in kwargs and os.getenv("HF_TOKEN"):
        kwargs["token"] = os.getenv("HF_TOKEN")

    try:
        if config_name:
            ds = load_dataset(hub_id, config_name, **kwargs)
        else:
            ds = load_dataset(hub_id, **kwargs)
        logger.info("✓ Loaded Hub dataset: %s/%s (%d samples)", hub_id, split, len(ds))
        return ds
    except Exception as exc:  # noqa: BLE001
        logger.warning("Hub load failed for %s (split=%s): %s", hub_id, split, exc)
        return None
