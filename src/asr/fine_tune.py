"""
Fine-tune Whisper on Common Voice Arabic using LoRA (PEFT).

LoRA reduces trainable parameters from ~1.5B to ~5M, making
fine-tuning feasible on CPU-only hardware (albeit slowly).
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset, Audio
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType

from config.settings import ASRConfig

logger = logging.getLogger(__name__)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Custom data collator for Whisper fine-tuning."""

    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Separate input features and labels
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Replace padding token id with -100 for loss masking
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if present at the start
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(batch: dict, processor: WhisperProcessor) -> dict:
    """Prepare a single batch for Whisper training."""
    audio = batch["audio"]
    input_features = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="np",
    ).input_features[0]

    batch["input_features"] = input_features

    # Tokenize the target text
    batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
    return batch


def run_asr_fine_tuning(config: ASRConfig | None = None) -> Path:
    """
    Fine-tune Whisper on Common Voice Arabic with LoRA.

    Parameters
    ----------
    config : ASRConfig, optional
        Training configuration.

    Returns
    -------
    Path
        Path to the saved fine-tuned model directory.
    """
    config = config or ASRConfig()
    output_dir = Path(config.output_dir) / "whisper-lora"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processor: %s", config.WHISPER_SMALL_AR)
    processor = WhisperProcessor.from_pretrained(config.WHISPER_SMALL_AR)

    # ── Load dataset ──────────────────────────────────────────────────────
    logger.info("Loading Common Voice Arabic dataset …")
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_language,
        split="train",
        trust_remote_code=True,
    )

    # Subsample if requested
    if config.max_train_samples:
        dataset = dataset.select(range(min(config.max_train_samples, len(dataset))))
        logger.info("Using %d training samples", len(dataset))

    # Cast audio to 16 kHz
    dataset = dataset.cast_column("audio", Audio(sampling_rate=config.sample_rate))

    # Preprocess
    logger.info("Preprocessing dataset …")
    dataset = dataset.map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=dataset.column_names,
        num_proc=1,
    )

    # ── Load model + LoRA ─────────────────────────────────────────────────
    logger.info("Loading Whisper model …")
    model = WhisperForConditionalGeneration.from_pretrained(config.WHISPER_SMALL_AR)

    # Apply LoRA
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Training arguments ────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=config.train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps if config.max_steps > 0 else -1,
        fp16=config.fp16,
        evaluation_strategy="no",
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        predict_with_generate=True,
        generation_max_length=225,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    # ── Data collator ─────────────────────────────────────────────────────
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )

    logger.info("Starting LoRA fine-tuning …")
    trainer.train()

    # Save LoRA adapter
    model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))
    logger.info("Fine-tuned model saved to: %s", output_dir)

    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper on Common Voice Arabic")
    parser.add_argument("--max-train-samples", type=int, default=50,
                        help="Max training samples (use small number for testing)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    config = ASRConfig(
        max_train_samples=args.max_train_samples,
        num_train_epochs=args.epochs,
    )
    if args.output_dir:
        config.output_dir = args.output_dir

    run_asr_fine_tuning(config)


if __name__ == "__main__":
    main()
