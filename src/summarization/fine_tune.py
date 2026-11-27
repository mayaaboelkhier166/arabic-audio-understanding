"""
Fine-tune summarization models on XL-Sum Arabic using LoRA (PEFT).
"""

import argparse
import logging
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

from config.settings import SummarizationConfig

logger = logging.getLogger(__name__)


def preprocess_function(examples, tokenizer, config):
    """Tokenize input texts and target summaries."""
    inputs = [text for text in examples["text"]]
    targets = [summary for summary in examples["summary"]]

    model_inputs = tokenizer(
        inputs,
        max_length=config.max_input_length,
        truncation=True,
        padding="max_length",
    )

    labels = tokenizer(
        targets,
        max_length=config.max_output_length,
        truncation=True,
        padding="max_length",
    )

    # Replace pad token id with -100 for loss masking
    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in labels["input_ids"]
    ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def run_summarization_fine_tuning(
    config: SummarizationConfig | None = None,
) -> Path:
    """
    Fine-tune a summarization model on XL-Sum Arabic with LoRA.

    Parameters
    ----------
    config : SummarizationConfig, optional

    Returns
    -------
    Path
        Path to the saved model directory.
    """
    config = config or SummarizationConfig()
    model_id = config.ARAT5  # Fine-tune AraT5 by default
    output_dir = Path(config.output_dir) / "arat5-lora"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load tokenizer ────────────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # ── Load dataset ──────────────────────────────────────────────────────
    logger.info("Loading XL-Sum Arabic …")
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_language,
        trust_remote_code=True,
    )

    if config.max_train_samples:
        dataset["train"] = dataset["train"].select(
            range(min(config.max_train_samples, len(dataset["train"])))
        )
    if config.max_eval_samples:
        dataset["validation"] = dataset["validation"].select(
            range(min(config.max_eval_samples, len(dataset["validation"])))
        )

    logger.info(
        "Dataset sizes — train: %d, validation: %d",
        len(dataset["train"]),
        len(dataset["validation"]),
    )

    # Tokenize
    tokenized = dataset.map(
        lambda ex: preprocess_function(ex, tokenizer, config),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    # ── Load model + LoRA ─────────────────────────────────────────────────
    logger.info("Loading model: %s", model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Training ──────────────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps if config.max_steps > 0 else -1,
        fp16=config.fp16,
        evaluation_strategy="steps",
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        predict_with_generate=True,
        generation_max_length=config.max_output_length,
        report_to="none",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, padding=True
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    logger.info("Starting LoRA fine-tuning for summarization …")
    trainer.train()

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Fine-tuned model saved to: %s", output_dir)

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune summarization model on XL-Sum Arabic"
    )
    parser.add_argument("--max-train-samples", type=int, default=50)
    parser.add_argument("--max-eval-samples", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    config = SummarizationConfig(
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        num_train_epochs=args.epochs,
    )
    run_summarization_fine_tuning(config)


if __name__ == "__main__":
    main()
