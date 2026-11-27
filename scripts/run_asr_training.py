"""
Run ASR training (LoRA fine-tuning on Common Voice Arabic).

Usage:
    python scripts/run_asr_training.py --max-train-samples 50 --epochs 3
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging
from src.asr.fine_tune import run_asr_fine_tuning
from config.settings import ASRConfig


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ASR model (LoRA)")
    parser.add_argument("--max-train-samples", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    setup_logging()

    config = ASRConfig(
        max_train_samples=args.max_train_samples,
        num_train_epochs=args.epochs,
        train_batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    if args.output_dir:
        config.output_dir = args.output_dir

    output = run_asr_fine_tuning(config)
    print(f"\n✅ Model saved to: {output}")


if __name__ == "__main__":
    main()
