"""
Run full evaluation across all modules: ASR, Summarization, Embeddings, Search.

Usage:
    python scripts/run_full_evaluation.py --max-samples 50
    python scripts/run_full_evaluation.py --max-samples 200 --engine hybrid
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.logging_config import setup_logging
from config.settings import RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description="Run all evaluations")
    parser.add_argument("--max-samples", type=int, default=50,
                        help="Max samples per evaluation")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--skip-summarization", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--skip-diarization", action="store_true")
    parser.add_argument("--dataset", type=str, default="fleurs",
                        choices=["common_voice", "masc", "fleurs"],
                        help="ASR dataset to evaluate on. 'fleurs' is the default — "
                             "Google FLEURS Arabic is non-gated and ships both audio + "
                             "transcripts, so WER actually computes. 'masc' is "
                             "offline-friendly but the upstream HF copy is audio-only "
                             "(no text), so it falls through to FLEURS automatically.")
    parser.add_argument("--engine", type=str, default="rerank",
                        choices=["semantic", "hybrid", "rerank"],
                        help="Search engine. Default 'rerank' (semantic + BM25 + "
                             "cross-encoder) typically gains +10-20 MRR points over "
                             "semantic-only.")
    parser.add_argument("--summarization-models", nargs="+", default=None,
                        help="Subset of summarization model ids to evaluate. "
                             "Default: all three (AraT5, mT5, AraBART).")
    parser.add_argument("--summarization-single", type=str, default=None,
                        help="Evaluate only this summarization model id. "
                             "Use on tight RAM (e.g. when API server is running).")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    all_results = {}

    # ── ASR Evaluation ────────────────────────────────────────────────────
    if not args.skip_asr:
        logger.info("=" * 60)
        logger.info("ASR EVALUATION")
        logger.info("=" * 60)
        try:
            from src.asr.evaluate_asr import run_asr_evaluation
            asr_results = run_asr_evaluation(
                max_samples=args.max_samples,
                dataset_name=args.dataset,
            )
            all_results["asr"] = asr_results
        except Exception as e:
            logger.error("ASR evaluation failed: %s", e)
            all_results["asr"] = {"error": str(e)}

    # ── Summarization Evaluation ──────────────────────────────────────────
    if not args.skip_summarization:
        logger.info("=" * 60)
        logger.info("SUMMARIZATION EVALUATION")
        logger.info("=" * 60)
        try:
            from src.summarization.evaluate_summarization import run_summarization_evaluation
            sum_models = (
                [args.summarization_single]
                if args.summarization_single
                else args.summarization_models
            )
            sum_results = run_summarization_evaluation(
                model_ids=sum_models,
                max_samples=args.max_samples,
            )
            all_results["summarization"] = sum_results
        except Exception as e:
            logger.error("Summarization evaluation failed: %s", e)
            all_results["summarization"] = {"error": str(e)}

    # ── Embedding Evaluation ──────────────────────────────────────────────
    if not args.skip_embeddings:
        logger.info("=" * 60)
        logger.info("EMBEDDING EVALUATION")
        logger.info("=" * 60)
        try:
            from src.embeddings.evaluate_embeddings import run_embedding_evaluation
            emb_results = run_embedding_evaluation(max_samples=args.max_samples)
            all_results["embeddings"] = emb_results
        except Exception as e:
            logger.error("Embedding evaluation failed: %s", e)
            all_results["embeddings"] = {"error": str(e)}

    # ── Search Evaluation ─────────────────────────────────────────────────
    if not args.skip_search:
        logger.info("=" * 60)
        logger.info("SEARCH EVALUATION")
        logger.info("=" * 60)
        try:
            from src.search.evaluate_search import run_search_evaluation
            search_results = run_search_evaluation(
                max_questions=args.max_samples,
                engine=args.engine,
            )
            all_results["search"] = search_results
        except Exception as e:
            logger.error("Search evaluation failed: %s", e)
            all_results["search"] = {"error": str(e)}

    # ── Diarization Evaluation ───────────────────────────────────────────
    if not args.skip_diarization:
        logger.info("=" * 60)
        logger.info("DIARIZATION EVALUATION (DER)")
        logger.info("=" * 60)
        try:
            from src.advanced.evaluate_diarization import evaluate_diarization_on_dataset
            der_results = evaluate_diarization_on_dataset(
                dataset_name="ami",
                max_samples=args.max_samples,
            )
            all_results["diarization"] = der_results
        except Exception as e:
            logger.error("Diarization evaluation failed: %s", e)
            all_results["diarization"] = {"error": str(e)}

    # ── Save combined results ─────────────────────────────────────────────
    output_dir = Path(RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "full_evaluation.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    logger.info("=" * 60)
    logger.info("All results saved to: %s", output_path)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for module, results in all_results.items():
        if isinstance(results, dict) and "error" in results:
            print(f"  {module}: X {results['error']}")
        elif isinstance(results, list):
            print(f"  {module}: OK {len(results)} model(s) evaluated")
        else:
            print(f"  {module}: OK Complete")
    print(f"\nFull report: {output_path}")


if __name__ == "__main__":
    main()
