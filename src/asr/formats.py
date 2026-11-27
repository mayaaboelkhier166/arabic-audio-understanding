"""
Timestamped output format exporters.

Converts transcription results with word-level or segment-level timestamps
into SRT, WebVTT, and JSON formats for production podcast UIs.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TimestampedWord:
    """A single word with timing information."""
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class TimestampedSegment:
    """A segment of text with timing information."""
    text: str
    start: float
    end: float
    speaker: str = ""
    words: Optional[List[TimestampedWord]] = None


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    """Format seconds as WebVTT timestamp: HH:MM:SS.mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def segments_to_srt(segments: List[TimestampedSegment]) -> str:
    """
    Convert timestamped segments to SRT format.

    Parameters
    ----------
    segments : list[TimestampedSegment]
        Segments with start/end times.

    Returns
    -------
    str
        SRT-formatted string.
    """
    lines = []
    for i, seg in enumerate(segments, start=1):
        speaker_prefix = f"[{seg.speaker}] " if seg.speaker else ""
        lines.append(str(i))
        lines.append(f"{_format_srt_time(seg.start)} --> {_format_srt_time(seg.end)}")
        lines.append(f"{speaker_prefix}{seg.text.strip()}")
        lines.append("")
    return "\n".join(lines)


def segments_to_vtt(segments: List[TimestampedSegment]) -> str:
    """
    Convert timestamped segments to WebVTT format.

    Parameters
    ----------
    segments : list[TimestampedSegment]
        Segments with start/end times.

    Returns
    -------
    str
        WebVTT-formatted string.
    """
    lines = ["WEBVTT", ""]
    for seg in segments:
        speaker_prefix = f"<v {seg.speaker}>" if seg.speaker else ""
        lines.append(f"{_format_vtt_time(seg.start)} --> {_format_vtt_time(seg.end)}")
        lines.append(f"{speaker_prefix}{seg.text.strip()}")
        lines.append("")
    return "\n".join(lines)


def segments_to_json(segments: List[TimestampedSegment], indent: int = 2) -> str:
    """
    Convert timestamped segments to JSON format with word-level timestamps.

    Parameters
    ----------
    segments : list[TimestampedSegment]
        Segments with start/end times and optional word-level data.
    indent : int
        JSON indentation level.

    Returns
    -------
    str
        JSON-formatted string.
    """
    data = []
    for seg in segments:
        entry = {
            "text": seg.text.strip(),
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
        }
        if seg.speaker:
            entry["speaker"] = seg.speaker
        if seg.words:
            entry["words"] = [
                {
                    "word": w.word,
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "probability": round(w.probability, 4),
                }
                for w in seg.words
            ]
        data.append(entry)
    return json.dumps(data, indent=indent, ensure_ascii=False)


def export_transcript(
    segments: List[TimestampedSegment],
    format: str = "srt",
    output_path: Optional[str | Path] = None,
) -> str:
    """
    Export timestamped segments in the specified format.

    Parameters
    ----------
    segments : list[TimestampedSegment]
        Segments with timing information.
    format : str
        Output format: ``"srt"``, ``"vtt"``, or ``"json"``.
    output_path : str | Path, optional
        If provided, write output to this file.

    Returns
    -------
    str
        Formatted transcript string.
    """
    format = format.lower().strip(".")
    if format == "srt":
        content = segments_to_srt(segments)
    elif format in ("vtt", "webvtt"):
        content = segments_to_vtt(segments)
    elif format == "json":
        content = segments_to_json(segments)
    else:
        raise ValueError(f"Unsupported format: '{format}'. Use srt, vtt, or json.")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(content, encoding="utf-8")
        logger.info("Exported transcript to %s (%s format)", output_path, format)

    return content
