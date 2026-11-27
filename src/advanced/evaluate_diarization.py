"""
Diarization Error Rate (DER) evaluation.

Uses pyannote.metrics to compute DER against labeled audio.
Critical for multi-speaker podcast transcription quality.
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from config.settings import RESULTS_DIR

logger = logging.getLogger(__name__)


def compute_der(
    reference_rttm: str,
    hypothesis_rttm: str,
    collar: float = 0.5,
    skip_overlap: bool = False,
) -> dict:
    """
    Compute Diarization Error Rate using pyannote.metrics.

    Parameters
    ----------
    reference_rttm : str
        Path to reference RTTM file.
    hypothesis_rttm : str
        Path to hypothesis RTTM file.
    collar : float
        Collar in seconds for boundary matching.
    skip_overlap : bool
        Skip overlapping speech regions.

    Returns
    -------
    dict
        ``{"der", "false_alarm", "missed_detection", "speaker_error", "num_speakers"}``
    """
    try:
        from pyannote.core import Annotation
        from pyannote.metrics.diarization import DiarizationErrorRate

        metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)

        # Load RTTM files
        reference = Annotation.from_rttm(reference_rttm)
        hypothesis = Annotation.from_rttm(hypothesis_rttm)

        der_value = metric(reference, hypothesis)

        # Get component errors
        components = metric.compute_components(reference, hypothesis)

        return {
            "der": float(der_value),
            "false_alarm": float(components.get("false alarm", 0)),
            "missed_detection": float(components.get("missed detection", 0)),
            "speaker_error": float(components.get("speaker error", 0)),
            "num_speakers_ref": len(reference.labels()),
            "num_speakers_hyp": len(hypothesis.labels()),
            "collar": collar,
        }
    except ImportError:
        logger.error("pyannote.metrics not installed. Install with: pip install pyannote.metrics")
        return {"error": "pyannote.metrics not available"}
    except Exception as exc:
        logger.error("DER computation failed: %s", exc)
        return {"error": str(exc)}


def evaluate_diarization_on_dataset(
    dataset_name: str = "ami",
    split: str = "test",
    max_samples: int | None = None,
    rttm_dir: str | None = None,
) -> dict:
    """
    Evaluate diarization on a labeled dataset (AMI or custom RTTM).

    For AMI: loads the pyannote/AMI pre-processed split which includes
    reference annotations. For custom datasets: reads RTTM files from
    rttm_dir.

    Parameters
    ----------
    dataset_name : str
        Dataset name: "ami" or "custom".
    split : str
        Dataset split.
    max_samples : int, optional
        Max number of samples to evaluate.
    rttm_dir : str, optional
        Directory with reference RTTM files (for custom datasets).

    Returns
    -------
    dict
        Aggregated DER results.
    """
    try:
        from pyannote.core import Annotation, Segment
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError as exc:
        logger.error(
            "pyannote.metrics not installed. Install with: pip install pyannote.metrics"
        )
        return {"error": f"Missing dependency: {exc}"}

    metric = DiarizationErrorRate(collar=0.5, skip_overlap=True)
    der_values = []

    if dataset_name == "ami":
        # Use pyannote's pre-processed AMI subset which includes
        # reference annotations in RTTM format.
        try:
            from pyannote.database import get_annotated
            from pyannote.database import FileFinder, Registry

            registry = Registry()
            registry.load_database("AMI-database.yml")
            protocol = registry.get_protocol("AMI.SpeakerDiarization.MixHeadset")

            files = list(protocol(split))
            if max_samples:
                files = files[:max_samples]

            for file in files:
                try:
                    reference = file["annotation"]
                    # Run diarizer on the audio
                    audio_path = file["audio"]
                    hyp_annotation = _run_diarizer_on_file(audio_path)
                    if hyp_annotation is None:
                        continue
                    der_value = metric(reference, hyp_annotation)
                    der_values.append(float(der_value))
                except Exception as exc:
                    logger.warning("AMI file failed: %s", exc)
                    continue

        except ImportError:
            logger.warning(
                "pyannote.database not available; falling back to AMI via HuggingFace"
            )
            der_values = _evaluate_ami_huggingface(
                split, max_samples, metric, Annotation, Segment
            )
        except Exception as exc:
            logger.warning("pyannote AMI protocol failed: %s", exc)
            der_values = _evaluate_ami_huggingface(
                split, max_samples, metric, Annotation, Segment
            )

    elif dataset_name == "custom" and rttm_dir:
        der_values = _evaluate_custom_rttm(
            rttm_dir, max_samples, metric, Annotation, Segment
        )
    else:
        logger.error("Unsupported dataset: %s (need rttm_dir for custom)", dataset_name)
        return {"error": f"Unsupported dataset: {dataset_name}"}

    if not der_values:
        return {"error": "No DER values computed — no valid samples processed"}

    avg_der = sum(der_values) / len(der_values)

    result = {
        "dataset": dataset_name,
        "split": split,
        "num_samples": len(der_values),
        "avg_der": avg_der,
        "min_der": min(der_values),
        "max_der": max(der_values),
    }

    # Save results
    output_path = Path(RESULTS_DIR) / "diarization_evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Save baseline
    baselines_dir = Path(RESULTS_DIR) / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    baseline_path = baselines_dir / f"diarization__{dataset_name}__{date_str}.json"
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info("DER evaluation complete: avg_der=%.4f on %d samples", avg_der, len(der_values))
    return result


def _diarize_array(diarizer, waveform, sr):
    """
    Run diarization on an in-memory waveform array.

    The SpeakerDiarizer API takes a file path (because pyannote does), so
    we materialise the array to a temp WAV first.  Returns a
    DiarizationResult or None on failure.
    """
    import tempfile
    import os
    try:
        import soundfile as sf
    except ImportError:
        logger.error("soundfile is required for in-memory diarization eval — pip install soundfile")
        return None

    fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="diareval_")
    os.close(fd)
    try:
        sf.write(tmp_path, waveform, int(sr))
        return diarizer.diarize(tmp_path)
    except Exception as exc:
        logger.warning("Diarization failed on temp wav: %s", exc)
        return None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _evaluate_ami_huggingface(
    split: str,
    max_samples: int | None,
    metric,
    Annotation,
    Segment,
) -> list[float]:
    """
    Fallback: evaluate on AMI loaded via HuggingFace datasets.

    AMI includes speaker labels per segment that we can use to build
    reference annotations. This is less precise than the pyannote
    protocol but works without pyannote.database.
    """
    der_values = []

    # Try a list of known AMI mirrors on HuggingFace.  The previous
    # ``vadimkotov/ami-meetings`` dataset was removed from the Hub, and
    # community mirrors come and go — try several before giving up.
    from datasets import load_dataset

    candidate_ids = [
        ("diarizers-community/ami", "ihm"),
        ("edinburghcstr/ami", "ihm"),
        ("ami", None),
    ]
    ds = None
    last_exc = None
    for ds_id, config in candidate_ids:
        try:
            if config:
                ds = load_dataset(ds_id, config, split=split, trust_remote_code=True)
            else:
                ds = load_dataset(ds_id, split=split, trust_remote_code=True)
            logger.info("Loaded AMI from HuggingFace: %s%s",
                        ds_id, f" ({config})" if config else "")
            break
        except Exception as exc:
            last_exc = exc
            logger.debug("AMI candidate %s failed: %s", ds_id, exc)
            continue

    if ds is None:
        logger.error(
            "Could not load AMI from any known HuggingFace mirror "
            "(last error: %s).  Use --dataset custom --rttm-dir <path> "
            "to evaluate against local RTTM files instead.",
            last_exc,
        )
        return []

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    try:
        from src.advanced.diarization import SpeakerDiarizer
        diarizer = SpeakerDiarizer()
    except ImportError:
        logger.error("Diarization module not available")
        return []
    except Exception as exc:
        logger.error("Failed to initialize diarizer: %s", exc)
        return []

    for i, item in enumerate(ds):
        try:
            audio = item.get("audio", {})
            waveform = audio.get("array")
            sr = audio.get("sampling_rate", 16000)

            if waveform is None:
                continue

            # Run diarization
            result = _diarize_array(diarizer, waveform, sr)
            if result is None:
                continue

            # Build hypothesis annotation from diarizer output
            hyp_annotation = Annotation()
            if hasattr(result, "segments") and result.segments:
                for seg in result.segments:
                    hyp_annotation[
                        Segment(seg.start_time, seg.end_time)
                    ] = seg.speaker_id

            # Build reference annotation.  Different AMI mirrors use
            # different field names for the ground-truth speaker labels:
            #   - diarizers-community/ami: parallel lists
            #     ``timestamps_start`` / ``timestamps_end`` / ``speakers``
            #   - edinburghcstr/ami: word-level ``words`` with ``speaker_id``
            #   - older mirrors: ``segment_speakers`` list of dicts
            ref_annotation = Annotation()
            if (
                "timestamps_start" in item
                and "timestamps_end" in item
                and "speakers" in item
            ):
                starts = item["timestamps_start"] or []
                ends = item["timestamps_end"] or []
                speakers = item["speakers"] or []
                for start, end, speaker in zip(starts, ends, speakers):
                    if end > start:
                        ref_annotation[Segment(float(start), float(end))] = str(speaker)
            elif "speaker_id" in item and "words" in item:
                for word_info in item["words"]:
                    start = word_info.get("start_time", 0)
                    end = word_info.get("end_time", start + 0.5)
                    speaker = word_info.get("speaker_id", "unknown")
                    ref_annotation[Segment(start, end)] = speaker
            elif "segment_speakers" in item:
                for seg_info in item["segment_speakers"]:
                    start = seg_info.get("start", 0)
                    end = seg_info.get("end", start + 1.0)
                    speaker = seg_info.get("speaker", "unknown")
                    ref_annotation[Segment(start, end)] = speaker
            else:
                logger.debug("Sample %d has no speaker reference — skipping", i)
                continue

            if len(ref_annotation) > 0 and len(hyp_annotation) > 0:
                der_value = metric(ref_annotation, hyp_annotation)
                der_values.append(float(der_value))

        except Exception as exc:
            logger.warning("Sample %d failed: %s", i, exc)
            continue

    return der_values


def _evaluate_custom_rttm(
    rttm_dir: str,
    max_samples: int | None,
    metric,
    Annotation,
    Segment,
) -> list[float]:
    """
    Evaluate on custom RTTM files from a directory.

    Each .rttm file should be named matching an audio file in the same
    directory. The audio file can be .wav, .mp3, etc.
    """
    der_values = []
    rttm_path = Path(rttm_dir)
    rttm_files = sorted(rttm_path.glob("*.rttm"))

    if max_samples:
        rttm_files = rttm_files[:max_samples]

    try:
        from src.advanced.diarization import SpeakerDiarizer
        diarizer = SpeakerDiarizer()
    except ImportError:
        logger.error("Diarization module not available")
        return []
    except Exception as exc:
        logger.error("Failed to initialize diarizer: %s", exc)
        return []

    for rttm_file in rttm_files:
        try:
            # Load reference from RTTM
            reference = Annotation.from_rttm(str(rttm_file))
            if len(reference) == 0:
                continue

            # Find matching audio file
            audio_candidates = list(rttm_path.glob(rttm_file.stem + ".*"))
            audio_file = next(
                (f for f in audio_candidates if f.suffix in (".wav", ".mp3", ".flac", ".m4a")),
                None,
            )
            if audio_file is None:
                logger.warning("No audio file for %s", rttm_file.name)
                continue

            # Load and run diarizer.  Pass the file path directly — no need
            # to round-trip through librosa for the on-disk RTTM case.
            result = diarizer.diarize(str(audio_file))
            if result is None:
                continue

            hyp_annotation = Annotation()
            if hasattr(result, "segments") and result.segments:
                for seg in result.segments:
                    hyp_annotation[
                        Segment(seg.start_time, seg.end_time)
                    ] = seg.speaker_id

            if len(hyp_annotation) > 0:
                der_value = metric(reference, hyp_annotation)
                der_values.append(float(der_value))

        except Exception as exc:
            logger.warning("RTTM file %s failed: %s", rttm_file.name, exc)
            continue

    return der_values


def _run_diarizer_on_file(audio_path):
    """Run diarizer on an audio file path, return Annotation or None."""
    try:
        from src.advanced.diarization import SpeakerDiarizer
        from pyannote.core import Annotation, Segment

        diarizer = SpeakerDiarizer()
        result = diarizer.diarize(str(audio_path))
        if result is None:
            return None

        hyp = Annotation()
        if hasattr(result, "segments") and result.segments:
            for seg in result.segments:
                hyp[Segment(seg.start_time, seg.end_time)] = seg.speaker_id
        return hyp if len(hyp) > 0 else None
    except Exception as exc:
        logger.warning("Diarizer failed on %s: %s", audio_path, exc)
        return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate diarization (DER)")
    parser.add_argument("--dataset", type=str, default="ami", choices=["ami", "custom"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--rttm-dir", type=str, default=None,
                        help="Directory with reference RTTM files (for --dataset custom)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    evaluate_diarization_on_dataset(args.dataset, args.split, args.max_samples, args.rttm_dir)


if __name__ == "__main__":
    main()
