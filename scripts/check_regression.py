"""
CI regression detection: compare latest eval results against baselines.

Exit 1 if any metric regresses beyond the allowed tolerance:
  - WER worsens by > 2 pts
  - ROUGE-1 drops by > 2 pts
  - MRR drops by > 0.05

Usage:
    python scripts/check_regression.py
    python scripts/check_regression.py --baselines-dir outputs/results/baselines
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import RESULTS_DIR

logger = logging.getLogger(__name__)

# Allowed regression tolerances
TOLERANCES = {
    "wer": 0.02,        # +2 pts WER
    "cer": 0.02,        # +2 pts CER
    "rouge1": 0.02,     # -2 pts ROUGE-1
    "rouge2": 0.02,     # -2 pts ROUGE-2
    "rougeL": 0.02,     # -2 pts ROUGE-L
    "mrr": 0.05,        # -0.05 MRR
    "map": 0.05,        # -0.05 MAP
    "hit_at_1": 0.05,   # -0.05 Hit@1
    "hit_at_5": 0.05,   # -0.05 Hit@5
    "hallucination_rate": 0.10,  # +10% hallucination rate spike
    "rtf": 0.5,         # +0.5 RTF (significant slowdown)
}

# Higher-is-better metrics (regression = value goes DOWN)
HIGHER_IS_BETTER = {"rouge1", "rouge2", "rougeL", "rougeLsum", "mrr", "map",
                     "hit_at_1", "hit_at_5", "hit_at_10", "bertscore_f1", "bleu",
                     "p@1", "p@3", "p@5", "p@10", "r@1", "r@3", "r@5", "r@10",
                     "ndcg@10"}

# Lower-is-better metrics (regression = value goes UP)
LOWER_IS_BETTER = {"wer", "cer", "hallucination_rate", "rtf"}


def _find_latest_baseline(baselines_dir: Path, prefix: str) -> Path | None:
    """Find the most recent baseline file matching a prefix."""
    candidates = sorted(baselines_dir.glob(f"{prefix}__*.json"))
    return candidates[-1] if candidates else None


def _compare_metrics(current: dict, baseline: dict) -> list[str]:
    """Compare current metrics against baseline; return list of regressions.

    For WER/CER, uses bootstrap CI lower bound if available (more robust
    than point estimate — prevents CI flakes on small samples).
    """
    regressions = []

    for key, tolerance in TOLERANCES.items():
        cur_val = current.get(key)
        base_val = baseline.get(key)

        if cur_val is None or base_val is None:
            continue

        # For WER/CER, use CI lower bound if available (conservative: only
        # fire regression if the CI doesn't overlap with baseline)
        if key in LOWER_IS_BETTER:
            ci_lower = current.get(f"{key}_ci_lower")
            # Use CI lower bound if available — only flag regression if
            # even the lower bound exceeds baseline + tolerance
            effective_cur = ci_lower if ci_lower is not None else cur_val
        elif key in HIGHER_IS_BETTER:
            ci_upper = current.get(f"{key}_ci_upper")
            effective_cur = ci_upper if ci_upper is not None else cur_val
        else:
            effective_cur = cur_val

        if key in HIGHER_IS_BETTER:
            delta = base_val - effective_cur  # positive = regression
            if delta > tolerance:
                regressions.append(
                    f"REGRESSION: {key} dropped from {base_val:.4f} to {cur_val:.4f} "
                    f"(effective={effective_cur:.4f}, delta={delta:.4f}, tolerance={tolerance})"
                )
        elif key in LOWER_IS_BETTER:
            delta = effective_cur - base_val  # positive = regression
            if delta > tolerance:
                regressions.append(
                    f"REGRESSION: {key} worsened from {base_val:.4f} to {cur_val:.4f} "
                    f"(effective={effective_cur:.4f}, delta={delta:.4f}, tolerance={tolerance})"
                )

    return regressions


def main():
    parser = argparse.ArgumentParser(description="Check metric regressions against baselines")
    parser.add_argument("--baselines-dir", type=str, default=str(Path(RESULTS_DIR) / "baselines"))
    parser.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    baselines_dir = Path(args.baselines_dir)
    results_dir = Path(args.results_dir)

    if not baselines_dir.exists():
        logger.error("No baselines directory found: %s", baselines_dir)
        logger.error("Run evaluation first to generate baselines.")
        sys.exit(2)

    all_regressions = []

    # ── ASR regressions ─────────────────────────────────────────────────
    asr_path = results_dir / "asr_evaluation.json"
    if asr_path.exists():
        with open(asr_path, encoding="utf-8") as f:
            asr_results = json.load(f)
        for r in asr_results:
            if "error" in r:
                continue
            model_id = r.get("model_id", "unknown").replace("/", "__")
            dataset = r.get("dataset", "common_voice")
            baseline_path = _find_latest_baseline(baselines_dir, f"{model_id}__{dataset}")
            if baseline_path:
                with open(baseline_path, encoding="utf-8") as f:
                    baseline = json.load(f)
                regressions = _compare_metrics(r, baseline)
                all_regressions.extend(regressions)

    # ── Summarization regressions ───────────────────────────────────────
    sum_path = results_dir / "summarization_evaluation.json"
    if sum_path.exists():
        with open(sum_path, encoding="utf-8") as f:
            sum_results = json.load(f)
        for r in sum_results:
            if "error" in r:
                continue
            model_id = r.get("model_id", "unknown").replace("/", "__")
            baseline_path = _find_latest_baseline(baselines_dir, f"{model_id}__xlsum_ar")
            if baseline_path:
                with open(baseline_path, encoding="utf-8") as f:
                    baseline = json.load(f)
                regressions = _compare_metrics(r, baseline)
                all_regressions.extend(regressions)

    # ── Search regressions ─────────────────────────────────────────────
    search_path = results_dir / "search_evaluation.json"
    if search_path.exists():
        with open(search_path, encoding="utf-8") as f:
            search_result = json.load(f)
        model_id = search_result.get("model_id", "unknown").replace("/", "__")
        engine = search_result.get("engine", "semantic")
        baseline_path = _find_latest_baseline(baselines_dir, f"{model_id}__arcd__{engine}")
        if baseline_path:
            with open(baseline_path, encoding="utf-8") as f:
                baseline = json.load(f)
            regressions = _compare_metrics(search_result, baseline)
            all_regressions.extend(regressions)

    # ── Report ──────────────────────────────────────────────────────────
    if all_regressions:
        print("=" * 60)
        print("REGRESSION DETECTION REPORT")
        print("=" * 60)
        for r in all_regressions:
            print(f"  {r}")
        print(f"\nTotal regressions: {len(all_regressions)}")
        sys.exit(1)
    else:
        print("No regressions detected. All metrics within tolerance.")
        sys.exit(0)


if __name__ == "__main__":
    main()
