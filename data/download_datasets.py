"""
Download all datasets required for the Arabic Audio Understanding system.

Datasets
--------
- Common Voice 14.0 (Arabic) â€” ASR training / evaluation
- MASC (Arabic Speech)       â€” ASR training / evaluation (alternative)
- XL-Sum (Arabic)            â€” Summarization training / evaluation
- ARCD                       â€” Search / QA evaluation
"""

import argparse
import logging
from pathlib import Path

from datasets import load_dataset

logger = logging.getLogger(__name__)

# â”€â”€ Dataset registry â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DATASETS = {
    "common_voice": {
        "path": "mozilla-foundation/common_voice",
        "name": "ar",
        "splits": ["train", "validation", "test"],
        "description": "Common Voice (Arabic) â€” ASR",
    },
    "masc": {
        "path": "hirundo-io/MASC",
        "name": None,
        "splits": ["train", "test"],
        "description": "MASC Arabic Speech Dataset â€” ASR",
    },
    "xlsum": {
        "path": "csebuetnlp/xlsum",
        "name": "arabic",
        "splits": ["train", "validation", "test"],
        "description": "XL-Sum Arabic (News Summaries) â€” Summarization",
    },
    "arcd": {
        "path": "hsseinmz/arcd",
        "name": None,
        "splits": ["train", "validation"],
        "description": "ARCD â€” Arabic Reading Comprehension Dataset",
    },
    "gigaword_manual": {
        "path": None,
        "name": None,
        "splits": [],
        "description": "Arabic Gigaword (manual/LDC dataset, not auto-downloadable)",
        "manual_only": True,
    },
}


def download_dataset(
    key: str,
    output_dir: Path,
    max_samples: int | None = None,
) -> None:
    """Download and cache a single dataset."""
    info = DATASETS[key]
    logger.info("Downloading %s  (%s) â€¦", key, info["description"])

    if info.get("manual_only") or not info.get("path"):
        logger.warning(
            "  [WARN] %s is manual-only. Please obtain it via its licensed source.",
            key,
        )
        return

    kwargs = {"path": info["path"]}
    if info["name"]:
        kwargs["name"] = info["name"]

    for split in info["splits"]:
        try:
            ds = load_dataset(**kwargs, split=split)
            if max_samples:
                ds = ds.select(range(min(max_samples, len(ds))))

            save_path = output_dir / key / split
            save_path.mkdir(parents=True, exist_ok=True)
            ds.save_to_disk(str(save_path))
            logger.info("  âœ“ %s/%s  â†’  %d samples  â†’  %s", key, split, len(ds), save_path)
        except Exception as exc:
            logger.error("  âœ— %s/%s failed: %s", key, split, exc)


def main():
    parser = argparse.ArgumentParser(description="Download project datasets")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "raw",
        help="Directory to store downloaded datasets",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()) + ["all"],
        default=["all"],
        help="Which datasets to download (default: all)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max samples per split (for quick testing)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    keys = list(DATASETS.keys()) if "all" in args.datasets else args.datasets
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for key in keys:
        download_dataset(key, args.output_dir, args.max_samples)

    logger.info("All downloads complete.")


if __name__ == "__main__":
    main()
