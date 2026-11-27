"""
Summarization evaluation script.

Compare models by ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum on XL-Sum Arabic test set.
Also reports BERTScore and BLEU for abstractive quality assessment.
"""

import argparse
import dataclasses as _dc
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from config.settings import SummarizationConfig, RESULTS_DIR
from src.summarization.models import create_summarizer
from src.utils.eval_dataset_loader import load_dataset_local_first
from src.utils.metrics import compute_rouge, compute_bertscore, compute_bleu

logger = logging.getLogger(__name__)


def evaluate_model(
    model_id: str,
    dataset,
    max_samples: int | None = None,
    config: SummarizationConfig | None = None,
) -> dict:
    """Evaluate a single summarization model."""
    config = config or SummarizationConfig()
    # Eval-time override: cap input length to keep CPU memory predictable.
    # Production keeps the full 1024-token default for summary quality;
    # eval is comparing model quality on small samples, so 512 is plenty.
    config = _dc.replace(config, max_input_length=512, max_output_length=200)
    model = create_summarizer(model_id, config=config)
    try:
        model.load()
    except (OSError, ValueError) as exc:
        # Fast tokenizer can fail on some models (tiktoken / protobuf mismatch).
        # The BaseSummarizer._load_tokenizer_with_fallback already retries with
        # use_fast=False, but if it still fails, log clearly and re-raise.
        logger.error(
            "Tokenizer loading failed for %s even after use_fast=False fallback: %s. "
            "Check transformers/tiktoken version compatibility.",
            model_id, exc,
        )
        raise

    references = []
    predictions = []
    total_time = 0.0

    samples = dataset
    if max_samples:
        samples = dataset.select(range(min(max_samples, len(dataset))))

    for sample in tqdm(samples, desc=f"Evaluating {model_id}"):
        text = sample["text"]
        reference = sample["summary"]

        start = time.time()
        prediction = model.summarize(text)
        total_time += time.time() - start

        references.append(reference)
        predictions.append(prediction)

    rouge_scores = compute_rouge(references, predictions)
    result = {
        "model_id": model_id,
        **rouge_scores,
        "num_samples": len(references),
        "total_time": total_time,
        "avg_time_per_sample": total_time / len(references) if references else 0,
    }

    # BERTScore + BLEU are opt-in.  BERTScore downloads xlm-roberta-base
    # (~1.1 GB) on first call and pushes RAM-tight machines into a Rust-side
    # OOM (uncatchable from Python — kills the eval process).  Enable with
    # METRIC_BERTSCORE=1 / METRIC_BLEU=1 once the system can spare the memory.
    if predictions and references:
        if os.getenv("METRIC_BERTSCORE", "0") == "1":
            result.update(compute_bertscore(references, predictions))
        else:
            logger.info("BERTScore disabled (set METRIC_BERTSCORE=1 to enable; needs ~1.5 GB RAM).")
        if os.getenv("METRIC_BLEU", "1") == "1":
            result.update(compute_bleu(references, predictions))

    logger.info(
        "Model: %s  |  R1: %.4f  R2: %.4f  RL: %.4f  RLsum: %.4f  |  %d samples",
        model_id,
        rouge_scores["rouge1"],
        rouge_scores["rouge2"],
        rouge_scores["rougeL"],
        rouge_scores["rougeLsum"],
        len(references),
    )
    return result


def run_summarization_evaluation(
    model_ids: list[str] | None = None,
    max_samples: int | None = None,
) -> list[dict]:
    """Evaluate multiple summarization models and return comparison."""
    config = SummarizationConfig()
    if model_ids is None:
        # Default eval set:
        #   - ARABART : current production default; abstractive Arabic
        #   - XLSUM_MT5 : trained directly on XL-Sum → highest ROUGE on this dataset
        #   - ARAT5 : original brief default; smaller / faster
        # mT5-Arabic is dropped from the default set (very close to AraT5; saves RAM).
        model_ids = [config.ARABART, config.XLSUM_MT5, config.ARAT5]

    logger.info("Loading XL-Sum Arabic test set …")
    # Local-first: prefer the Arrow snapshot under data/raw/xlsum/test/
    # so we don't depend on the (often gated / renamed) HF Hub copy.
    dataset = load_dataset_local_first(
        "csebuetnlp/xlsum",
        local_name="xlsum",
        split="test",
        fallback_split="validation",
        config_name="arabic",
    )
    if dataset is None:
        logger.error("XL-Sum unavailable both locally and on Hub.")
        return [{"model_id": "N/A", "error": "XL-Sum dataset unavailable"}]

    results = []
    for model_id in model_ids:
        try:
            logger.info("Evaluating model: %s", model_id)
            result = evaluate_model(model_id, dataset, max_samples, config)
            results.append(result)
        except MemoryError:
            logger.error(
                "OUT OF MEMORY evaluating %s. "
                "Try: --max-samples 10, or skip other models. "
                "On CPU, only one model can be loaded at a time.",
                model_id,
            )
            results.append({"model_id": model_id, "error": "MemoryError — insufficient RAM"})
        except Exception as exc:
            logger.error("Failed to evaluate %s: %s", model_id, exc)
            results.append({"model_id": model_id, "error": str(exc)})
        finally:
            # Aggressive cleanup so the next model's load() doesn't have to
            # share process memory with the previous model's tensors.
            #   - evaluate_model() returned, so the BaseSummarizer instance
            #     is already unreferenced — but Python's GC sometimes needs
            #     two passes to break cyclic references inside transformers
            #     models (model ↔ config ↔ tokenizer hold each other).
            #   - On GPU, empty_cache() releases cached blocks back to the
            #     allocator; ipc_collect() drops cross-process IPC handles.
            import gc
            gc.collect()
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except ImportError:
                pass
            # Best-effort: ask the OS allocator to actually release pages
            # back (otherwise Windows shows the process holding the high
            # watermark even after Python frees the objects).
            try:
                import ctypes
                if hasattr(ctypes, "windll"):
                    ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
            except Exception:
                pass

    # Save results
    output_path = Path(RESULTS_DIR) / "summarization_evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to: %s", output_path)

    # Save baselines
    baselines_dir = Path(RESULTS_DIR) / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    for r in results:
        if "error" in r:
            continue
        mid = r.get("model_id", "unknown").replace("/", "__")
        path = baselines_dir / f"{mid}__xlsum_ar__{date_str}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate summarization models")
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Subset of summarization model ids to evaluate.",
    )
    parser.add_argument(
        "--single-model", type=str, default=None,
        help="Evaluate just one model id (overrides --models). "
             "Use this when you keep hitting OOM — runs one model at a time.",
    )
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    model_ids = [args.single_model] if args.single_model else args.models
    run_summarization_evaluation(model_ids, args.max_samples)


if __name__ == "__main__":
    main()
