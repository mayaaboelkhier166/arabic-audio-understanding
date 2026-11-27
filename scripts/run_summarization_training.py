"""
Run summarization training (LoRA fine-tuning on XL-Sum Arabic).

Usage:
    python scripts/run_summarization_training.py --max-train-samples 50 --epochs 3
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging
from src.summarization.fine_tune import run_summarization_fine_tuning
from config.settings import SummarizationConfig


def main():
    parser = argparse.ArgumentParser(description="Fine-tune summarization model (LoRA)")
    parser.add_argument("--max-train-samples", type=int, default=50)
    parser.add_argument("--max-eval-samples", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    setup_logging()

    config = SummarizationConfig(
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        num_train_epochs=args.epochs,
        train_batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    output = run_summarization_fine_tuning(config)
    print(f"\n✅ Model saved to: {output}")


if __name__ == "__main__":
    main()
