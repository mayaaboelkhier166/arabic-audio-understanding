"""
Evaluation metric helpers.

Thin wrappers around ``jiwer``, ``evaluate``, and custom ranking
metrics so every evaluation script uses the same implementations.

Includes Arabic-aware ROUGE tokenization, CER, WER breakdown,
nDCG, MAP, Hit@K, BERTScore, and BLEU.
"""

import logging
from typing import Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Word Error Rate (ASR) ────────────────────────────────────────────────────

def compute_wer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """
    Compute Word Error Rate between *reference* and *hypothesis*.

    Parameters
    ----------
    reference : str
        Ground-truth transcription.
    hypothesis : str
        Model-predicted transcription.
    normalize : bool
        If True, apply Arabic normalisation before computing WER.

    Returns
    -------
    float
        WER (0.0 = perfect, >1.0 possible with many insertions).
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        reference = normalize_arabic_for_wer(reference)
        hypothesis = normalize_arabic_for_wer(hypothesis)

    if not reference.strip():
        logger.warning("Empty reference — returning WER = 1.0")
        return 1.0

    wer = jiwer.wer(reference, hypothesis)
    return float(wer)


def compute_cer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """
    Compute Character Error Rate between *reference* and *hypothesis*.

    Arabic ASR errors are often single-character (alef/yaa/teh marbuta)
    — CER catches what WER misses.

    Parameters
    ----------
    reference : str
        Ground-truth transcription.
    hypothesis : str
        Model-predicted transcription.
    normalize : bool
        If True, apply Arabic normalisation before computing CER.

    Returns
    -------
    float
        CER (0.0 = perfect).
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        reference = normalize_arabic_for_wer(reference)
        hypothesis = normalize_arabic_for_wer(hypothesis)

    if not reference.strip():
        logger.warning("Empty reference — returning CER = 1.0")
        return 1.0

    cer = jiwer.cer(reference, hypothesis)
    return float(cer)


def compute_wer_detailed(
    reference: str, hypothesis: str, normalize: bool = True
) -> Dict[str, float]:
    """
    Compute WER plus substitution / insertion / deletion / hits breakdown.

    Returns
    -------
    dict
        ``{"wer", "cer", "substitutions", "insertions", "deletions", "hits"}``
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        reference = normalize_arabic_for_wer(reference)
        hypothesis = normalize_arabic_for_wer(hypothesis)

    if not reference.strip():
        return {
            "wer": 1.0, "cer": 1.0,
            "substitutions": 0, "insertions": 0, "deletions": 0, "hits": 0,
        }

    # jiwer 3.x replaced ``compute_measures`` with ``process_words``.
    out = jiwer.process_words(reference, hypothesis)
    cer = jiwer.cer(reference, hypothesis)
    return {
        "wer": float(out.wer),
        "cer": float(cer),
        "substitutions": int(out.substitutions),
        "insertions": int(out.insertions),
        "deletions": int(out.deletions),
        "hits": int(out.hits),
    }


def compute_wer_batch(
    references: List[str],
    hypotheses: List[str],
    normalize: bool = True,
) -> Dict[str, float]:
    """
    Compute aggregate WER over a list of reference/hypothesis pairs.

    Filters out empty references and references shorter than 3 words
    before aggregation to avoid artificial inflation.

    Returns
    -------
    dict
        ``{"wer", "cer", "num_samples", "num_skipped",
           "avg_substitutions", "avg_insertions", "avg_deletions"}``
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        references = [normalize_arabic_for_wer(r) for r in references]
        hypotheses = [normalize_arabic_for_wer(h) for h in hypotheses]

    # Filter empty / too-short references
    valid_pairs = []
    skipped = 0
    for ref, hyp in zip(references, hypotheses):
        if not ref.strip() or len(ref.split()) < 3:
            skipped += 1
            continue
        valid_pairs.append((ref, hyp))

    if not valid_pairs:
        return {"wer": 1.0, "cer": 1.0, "num_samples": 0, "num_skipped": skipped,
                "avg_substitutions": 0, "avg_insertions": 0, "avg_deletions": 0}

    refs, hyps = zip(*valid_pairs)
    wer = jiwer.wer(list(refs), list(hyps))
    cer = jiwer.cer(list(refs), list(hyps))

    # Aggregate breakdown — jiwer 3.x: process_words returns a WordOutput
    total_sub = total_ins = total_del = 0
    for ref, hyp in valid_pairs:
        out = jiwer.process_words(ref, hyp)
        total_sub += int(out.substitutions)
        total_ins += int(out.insertions)
        total_del += int(out.deletions)

    n = len(valid_pairs)
    return {
        "wer": float(wer),
        "cer": float(cer),
        "num_samples": n,
        "num_skipped": skipped,
        "avg_substitutions": round(total_sub / n, 2),
        "avg_insertions": round(total_ins / n, 2),
        "avg_deletions": round(total_del / n, 2),
    }


# ── ROUGE (Summarization) ────────────────────────────────────────────────────

def _arabic_tokenize(text: str) -> List[str]:
    """
    Tokenize Arabic text using pyarabic, with whitespace fallback.

    This properly handles attached clitics (و-, ال-, -ك, -ها) that
    default whitespace tokenization treats as single tokens.
    """
    try:
        from pyarabic.araby import tokenize
        return tokenize(text)
    except ImportError:
        pass
    return text.split()


def compute_rouge(
    references: List[str],
    predictions: List[str],
    normalize: bool = True,
    tokenizer: Optional[Callable[[str], List[str]]] = None,
) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum F1 scores.

    Parameters
    ----------
    references : list[str]
        Ground-truth summaries.
    predictions : list[str]
        Model-generated summaries.
    normalize : bool
        If True, apply Arabic normalisation (same as WER) before computing.
    tokenizer : callable, optional
        Tokenizer for ROUGE.  Defaults to ``pyarabic.araby.tokenize``
        for proper Arabic clitic handling.

    Returns
    -------
    dict
        ``{"rouge1", "rouge2", "rougeL", "rougeLsum"}``
    """
    import evaluate

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        references = [normalize_arabic_for_wer(r) for r in references]
        predictions = [normalize_arabic_for_wer(p) for p in predictions]

    rouge = evaluate.load("rouge")

    # Use Arabic tokenizer if none provided
    tok = tokenizer or _arabic_tokenize

    results = rouge.compute(
        predictions=predictions,
        references=references,
        use_aggregator=True,
        tokenizer=tok,
        rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],
    )
    return {
        "rouge1": float(results["rouge1"]),
        "rouge2": float(results["rouge2"]),
        "rougeL": float(results["rougeL"]),
        "rougeLsum": float(results.get("rougeLsum", results["rougeL"])),
    }


def compute_bertscore(
    references: List[str],
    predictions: List[str],
    model_type: str = "xlm-roberta-base",
) -> Dict[str, float]:
    """
    Compute BERTScore (multilingual) alongside ROUGE to expose when
    ROUGE understates abstractive quality.

    Parameters
    ----------
    references : list[str]
        Ground-truth summaries.
    predictions : list[str]
        Model-generated summaries.
    model_type : str
        BERTScore model.  ``xlm-roberta-base`` covers Arabic well.

    Returns
    -------
    dict
        ``{"bertscore_precision", "bertscore_recall", "bertscore_f1"}``
    """
    try:
        import evaluate
        bertscore = evaluate.load("bertscore")
        results = bertscore.compute(
            predictions=predictions,
            references=references,
            model_type=model_type,
            lang="ar",
        )
        return {
            "bertscore_precision": float(np.mean(results["precision"])),
            "bertscore_recall": float(np.mean(results["recall"])),
            "bertscore_f1": float(np.mean(results["f1"])),
        }
    except Exception as exc:
        logger.warning("BERTScore computation failed (%s). Returning zeros.", exc)
        return {"bertscore_precision": 0.0, "bertscore_recall": 0.0, "bertscore_f1": 0.0}


def compute_bleu(
    references: List[str],
    predictions: List[str],
) -> Dict[str, float]:
    """
    Compute BLEU score as a complement to ROUGE.

    Returns
    -------
    dict
        ``{"bleu"}``
    """
    try:
        import evaluate
        bleu = evaluate.load("bleu")
        results = bleu.compute(
            predictions=predictions,
            references=[[r] for r in references],
        )
        return {"bleu": float(results["bleu"])}
    except Exception as exc:
        logger.warning("BLEU computation failed (%s). Returning zero.", exc)
        return {"bleu": 0.0}


# ── Ranking / Retrieval Metrics (Search) ─────────────────────────────────────

def compute_precision_at_k(
    relevant: List[str],
    retrieved: List[str],
    k: int = 5,
) -> float:
    """
    Precision@K: fraction of the top-K retrieved items that are relevant.
    """
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    relevant_set = set(relevant)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / len(top_k)


def compute_recall_at_k(
    relevant: List[str],
    retrieved: List[str],
    k: int = 5,
) -> float:
    """
    Recall@K: fraction of relevant items that appear in the top-K.
    """
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    hits = sum(1 for doc_id in relevant if doc_id in top_k)
    return hits / len(relevant)


def compute_hit_at_k(
    relevant: List[str],
    retrieved: List[str],
    k: int = 5,
) -> float:
    """
    Hit@K: 1 if *any* relevant document appears in top-K, else 0.

    Cleaner than R@K when there is exactly one relevant document (ARCD).
    """
    relevant_set = set(relevant)
    return 1.0 if any(doc_id in relevant_set for doc_id in retrieved[:k]) else 0.0


def compute_mrr(
    relevant: List[str],
    retrieved: List[str],
) -> float:
    """
    Mean Reciprocal Rank: 1 / rank of the first relevant result.
    """
    relevant_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    relevant: List[str],
    retrieved: List[str],
    k: int = 10,
) -> float:
    """
    Normalised Discounted Cumulative Gain at K.

    For binary relevance, DCG@K = sum_{i=1..K} rel_i / log2(i+1),
    normalised by the ideal DCG (all relevant at the top).
    """
    relevant_set = set(relevant)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant_set:
            dcg += 1.0 / np.log2(i + 1)

    # Ideal: all relevant docs at the top
    ideal = 0.0
    for i in range(1, min(len(relevant), k) + 1):
        ideal += 1.0 / np.log2(i + 1)

    return dcg / ideal if ideal > 0 else 0.0


def compute_map(
    relevants: List[List[str]],
    retrieveds: List[List[str]],
) -> float:
    """
    Mean Average Precision over many queries.
    """
    if not relevants:
        return 0.0

    aps = []
    for rel, ret in zip(relevants, retrieveds):
        relevant_set = set(rel)
        hits = 0
        precision_sum = 0.0
        for i, doc_id in enumerate(ret, start=1):
            if doc_id in relevant_set:
                hits += 1
                precision_sum += hits / i
        ap = precision_sum / len(rel) if rel else 0.0
        aps.append(ap)

    return float(np.mean(aps))


def compute_mrr_batch(
    relevants: List[List[str]],
    retrieveds: List[List[str]],
) -> float:
    """Compute mean MRR over many queries."""
    if not relevants:
        return 0.0
    scores = [compute_mrr(rel, ret) for rel, ret in zip(relevants, retrieveds)]
    return float(np.mean(scores))


def compute_ranking_metrics_curve(
    relevants: List[List[str]],
    retrieveds: List[List[str]],
    k_values: Optional[List[int]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute P@K, R@K, Hit@K, nDCG@K, MRR, MAP across multiple K values.

    This is the single entry point for search evaluation — returns a
    full curve instead of a single-K number, which is essential for ARCD
    where P@5 max is 0.2 (one relevant doc).

    Parameters
    ----------
    relevants : list[list[str]]
        Per-query relevant doc IDs.
    retrieveds : list[list[str]]
        Per-query ranked retrieved doc IDs.
    k_values : list[int], optional
        K values to report. Default ``[1, 3, 5, 10]``.

    Returns
    -------
    dict
        ``{
            "P@K": {1: float, 3: float, ...},
            "R@K": {...},
            "Hit@K": {...},
            "nDCG@K": {...},
            "MRR": float,
            "MAP": float,
        }``
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    p_at_k = {k: [] for k in k_values}
    r_at_k = {k: [] for k in k_values}
    hit_at_k = {k: [] for k in k_values}
    ndcg_at_k = {k: [] for k in k_values}
    mrrs = []

    for rel, ret in zip(relevants, retrieveds):
        for k in k_values:
            p_at_k[k].append(compute_precision_at_k(rel, ret, k))
            r_at_k[k].append(compute_recall_at_k(rel, ret, k))
            hit_at_k[k].append(compute_hit_at_k(rel, ret, k))
            ndcg_at_k[k].append(compute_ndcg_at_k(rel, ret, k))
        mrrs.append(compute_mrr(rel, ret))

    return {
        "P@K": {k: float(np.mean(p_at_k[k])) for k in k_values},
        "R@K": {k: float(np.mean(r_at_k[k])) for k in k_values},
        "Hit@K": {k: float(np.mean(hit_at_k[k])) for k in k_values},
        "nDCG@K": {k: float(np.mean(ndcg_at_k[k])) for k in k_values},
        "MRR": float(np.mean(mrrs)),
        "MAP": compute_map(relevants, retrieveds),
    }


# ── B4: Evaluation rigor additions ─────────────────────────────────────────

def compute_bootstrap_ci(
    values: List[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """
    Bootstrap confidence interval for a list of per-sample metric values.

    A 1-pt WER difference at n=50 samples is often not statistically
    significant.  This prevents the regression gate from firing on noise.

    Parameters
    ----------
    values : list[float]
        Per-sample metric values (e.g., per-sample WER).
    n_resamples : int
        Number of bootstrap resamples.
    confidence : float
        Confidence level (0.95 = 95% CI).

    Returns
    -------
    dict
        ``{"mean", "ci_lower", "ci_upper", "std"}``
    """
    if not values:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "std": 0.0}

    if len(values) < 30:
        logger.warning(
            "Bootstrap CI computed with only n=%d samples — CI width may be "
            "unreliable. Treat with caution.", len(values),
        )

    values_arr = np.array(values)
    point_estimate = float(np.mean(values_arr))

    rng = np.random.default_rng(42)
    boot_means = []
    for _ in range(n_resamples):
        sample = rng.choice(values_arr, size=len(values_arr), replace=True)
        boot_means.append(float(np.mean(sample)))

    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))

    return {
        "mean": point_estimate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std": float(np.std(values_arr)),
    }


def compute_wer_by_length_bucket(
    references: List[str],
    hypotheses: List[str],
    durations: List[float],
    normalize: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    WER per audio-length bucket: short (<10s), medium (10-60s), long (>60s).

    WER differs by 5-10 pts across buckets — this reveals where the model
    struggles.
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        references = [normalize_arabic_for_wer(r) for r in references]
        hypotheses = [normalize_arabic_for_wer(h) for h in hypotheses]

    buckets = {"short": [], "medium": [], "long": []}
    bucket_defs = {"short": (0, 10), "medium": (10, 60), "long": (60, float("inf"))}

    for ref, hyp, dur in zip(references, hypotheses, durations):
        if not ref.strip():
            continue
        for bname, (lo, hi) in bucket_defs.items():
            if lo <= dur < hi:
                buckets[bname].append((ref, hyp))
                break

    results = {}
    for bname, pairs in buckets.items():
        if not pairs:
            results[bname] = {"wer": 0.0, "cer": 0.0, "num_samples": 0}
            continue
        refs, hyps = zip(*pairs)
        wer = jiwer.wer(list(refs), list(hyps))
        cer = jiwer.cer(list(refs), list(hyps))
        per_sample_wers = [jiwer.wer(r, h) for r, h in pairs]
        ci = compute_bootstrap_ci(per_sample_wers)
        results[bname] = {
            "wer": float(wer),
            "cer": float(cer),
            "num_samples": len(pairs),
            "wer_ci_lower": ci["ci_lower"],
            "wer_ci_upper": ci["ci_upper"],
        }

    return results


def compute_confusion_matrix(
    references: List[str],
    hypotheses: List[str],
    normalize: bool = True,
) -> Dict[str, Dict[str, int]]:
    """
    Build a character-level confusion matrix from jiwer output.

    Targets the next normalization improvement: if 30% of errors are
    alef-variant confusion, the normalizer needs work.
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        references = [normalize_arabic_for_wer(r) for r in references]
        hypotheses = [normalize_arabic_for_wer(h) for h in hypotheses]

    # Key Arabic characters that are commonly confused
    target_chars = set("ا أ إ آ ي ى ة ه و ؤ ئ".replace(" ", ""))
    confusion = {c: {} for c in target_chars}

    for ref, hyp in zip(references, hypotheses):
        # Use jiwer's word alignment to find substitutions
        try:
            output = jiwer.process_words(ref, hyp)
            for ref_word, hyp_word in zip(output.references, output.hypotheses):
                # Character-level alignment within substituted words
                if ref_word != hyp_word:
                    for rc, hc in zip(ref_word, hyp_word):
                        if rc in target_chars:
                            confusion[rc][hc] = confusion[rc].get(hc, 0) + 1
                        if hc in target_chars and rc not in target_chars:
                            confusion[hc]["<ins>"] = confusion[hc].get("<ins>", 0) + 1
        except Exception:
            continue

    return confusion


def compute_hallucination_rate(
    segments: List[dict],
    no_speech_threshold: float = 0.6,
    logprob_threshold: float = -1.0,
    compression_ratio_threshold: float = 2.4,
) -> Dict[str, float]:
    """
    Compute hallucination rate from segment-level confidence data.

    Count segments dropped by the logprob/compression-ratio gates.
    A spike in hallucination rate is a leading indicator of model
    degradation, separate from WER.

    Parameters
    ----------
    segments : list[dict]
        Each dict should have keys: avg_logprob, no_speech_prob, compression_ratio.

    Returns
    -------
    dict
        ``{"hallucination_rate", "num_dropped", "num_total", "drop_reasons"}``
    """
    if not segments:
        return {"hallucination_rate": 0.0, "num_dropped": 0, "num_total": 0,
                "drop_reasons": {}}

    dropped = 0
    reasons = {"no_speech": 0, "low_logprob": 0, "compression_loop": 0}

    for seg in segments:
        if seg.get("no_speech_prob", 0) > no_speech_threshold:
            dropped += 1
            reasons["no_speech"] += 1
        elif seg.get("avg_logprob", 0) < logprob_threshold:
            dropped += 1
            reasons["low_logprob"] += 1
        elif seg.get("compression_ratio", 0) > compression_ratio_threshold:
            dropped += 1
            reasons["compression_loop"] += 1

    return {
        "hallucination_rate": dropped / len(segments),
        "num_dropped": dropped,
        "num_total": len(segments),
        "drop_reasons": reasons,
    }


def compute_wer_by_speaker(
    references: List[str],
    hypotheses: List[str],
    speaker_ids: List[str],
    normalize: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Per-speaker WER — different mics/speakers produce different WER.

    Useful for podcast hosts: "your guest's mic gives 18% WER vs your 9%".
    """
    import jiwer

    if normalize:
        from src.utils.arabic_text_utils import normalize_arabic_for_wer
        references = [normalize_arabic_for_wer(r) for r in references]
        hypotheses = [normalize_arabic_for_wer(h) for h in hypotheses]

    speaker_data: Dict[str, List[tuple]] = {}
    for ref, hyp, spk in zip(references, hypotheses, speaker_ids):
        if not ref.strip():
            continue
        speaker_data.setdefault(spk, []).append((ref, hyp))

    results = {}
    for spk, pairs in speaker_data.items():
        refs, hyps = zip(*pairs)
        results[spk] = {
            "wer": float(jiwer.wer(list(refs), list(hyps))),
            "cer": float(jiwer.cer(list(refs), list(hyps))),
            "num_samples": len(pairs),
        }

    return results
