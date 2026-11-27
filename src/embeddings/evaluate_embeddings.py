"""
Embedding evaluation script.

Compare embedding models on ARCD passage retrieval accuracy.
Uses full ranking metrics curve (P@K, Hit@K, nDCG@K, MRR, MAP).
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from config.settings import EmbeddingConfig, SearchConfig, RESULTS_DIR
from src.embeddings.encoder import SemanticEncoder
from src.utils.metrics import compute_ranking_metrics_curve

logger = logging.getLogger(__name__)


def evaluate_embedding_model(
    model_id: str,
    max_samples: int | None = None,
) -> dict:
    """
    Evaluate an embedding model on ARCD passage retrieval.

    Steps:
      1. Load ARCD dataset
      2. Encode all unique contexts (passages)
      3. For each question, rank passages by cosine similarity
      4. Compute ranking metrics curve
    """
    logger.info("Evaluating embedding model: %s", model_id)
    encoder = SemanticEncoder(model_id=model_id)

    # Load ARCD
    search_config = SearchConfig()
    dataset = load_dataset(
        search_config.eval_dataset, split="validation", trust_remote_code=True
    )

    # Extract unique contexts and questions
    contexts = []
    context_set = set()
    questions = []
    relevant_contexts = []

    for item in dataset:
        context = item["context"]
        if context not in context_set:
            context_set.add(context)
            contexts.append(context)

        question = item["question"]
        ctx_idx = contexts.index(context)
        questions.append(question)
        relevant_contexts.append(ctx_idx)

    if max_samples:
        questions = questions[:max_samples]
        relevant_contexts = relevant_contexts[:max_samples]

    logger.info("Contexts: %d, Questions: %d", len(contexts), len(questions))

    # Encode contexts
    start = time.time()
    context_embeddings = encoder.encode_texts(contexts)
    encode_time = time.time() - start

    # Evaluate retrieval
    all_relevants = []
    all_retrieveds = []

    for i, question in enumerate(tqdm(questions, desc="Retrieval")):
        q_embedding = encoder.encode_text(question)

        # Cosine similarity (embeddings are normalised ⇒ dot product)
        scores = np.dot(context_embeddings, q_embedding)
        ranked_indices = np.argsort(-scores).tolist()
        ranked_ids = [str(idx) for idx in ranked_indices]

        relevant_id = str(relevant_contexts[i])

        all_relevants.append([relevant_id])
        all_retrieveds.append(ranked_ids)

    # Compute full metrics curve
    metrics = compute_ranking_metrics_curve(all_relevants, all_retrieveds)

    result = {
        "model_id": model_id,
        "dimension": encoder.dimension,
        **{f"P@{k}": v for k, v in metrics["P@K"].items()},
        **{f"R@{k}": v for k, v in metrics["R@K"].items()},
        **{f"Hit@{k}": v for k, v in metrics["Hit@K"].items()},
        **{f"nDCG@{k}": v for k, v in metrics["nDCG@K"].items()},
        "MRR": metrics["MRR"],
        "MAP": metrics["MAP"],
        "num_questions": len(questions),
        "num_contexts": len(contexts),
        "context_encode_time": encode_time,
    }

    logger.info(
        "Model: %s  |  Hit@1: %.4f  Hit@5: %.4f  MRR: %.4f  MAP: %.4f",
        model_id,
        metrics["Hit@K"].get(1, 0),
        metrics["Hit@K"].get(5, 0),
        metrics["MRR"],
        metrics["MAP"],
    )
    return result


def run_embedding_evaluation(
    model_ids: list[str] | None = None,
    max_samples: int | None = None,
) -> list[dict]:
    """Evaluate multiple embedding models."""
    config = EmbeddingConfig()
    if model_ids is None:
        # Default eval set ordered cheapest → priciest so a paging-file
        # OOM on a heavier model still leaves us with valid results.
        #   E5-small  ~470 MB / 384-dim — RAM-friendly winner on Arabic IR
        #   MPNet     ~470 MB / 768-dim — strong multilingual baseline
        #   LaBSE     ~1.8 GB / 768-dim — battle-tested but the heaviest
        # Add ``intfloat/multilingual-e5-large`` (1024-dim, ~2.2 GB) via
        # ``--models`` when RAM is available — usually the strongest.
        model_ids = [config.E5_SMALL, config.MPNET, config.LABSE]

    results = []
    for model_id in model_ids:
        try:
            result = evaluate_embedding_model(model_id, max_samples)
            results.append(result)
        except Exception as exc:
            logger.error("Failed to evaluate %s: %s", model_id, exc)
            results.append({"model_id": model_id, "error": str(exc)})

    output_path = Path(RESULTS_DIR) / "embedding_evaluation.json"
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
        path = baselines_dir / f"{mid}__arcd_emb__{date_str}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate embedding models")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_embedding_evaluation(args.models, args.max_samples)


if __name__ == "__main__":
    main()
