"""
Regression tests for ASR transcript quality helpers.

These pin the bug class where Whisper falls into a degenerate decoder
loop on silence/music and emits hundreds of repeated chars or digraphs.
The cleanup pipeline must collapse the runs without mangling normal
prose, and the quality gate must flag the resulting low-information
transcripts so we don't try to summarize garbage.
"""

import pytest

from src.utils.text_quality import (
    clean_asr_repetition_noise,
    detect_script_language,
    looks_repetitive_or_low_information,
)


# ── clean_asr_repetition_noise ──────────────────────────────────────


def test_collapses_single_char_loop():
    """A long run of a single character must be collapsed to ≤3 occurrences."""
    inp = "ه" * 500
    out = clean_asr_repetition_noise(inp)
    # Exactly the same character → expect ≤3 'ه' total in the output.
    assert out.count("ه") <= 3, f"single-char loop survived: {out!r}"


def test_collapses_diacritic_char_loop():
    """The diacritic-marked variant 'هُهُهُ...' must also collapse."""
    inp = "هُهُهُهُهُهُهُهُهُهُهُهُهُهُهُهُهُهُهُهُ" * 5
    out = clean_asr_repetition_noise(inp)
    # After diacritic stripping + single-char collapse, output should be tiny.
    assert len(out) <= 10, f"diacritic loop survived: {out!r}"


def test_collapses_digraph_loop():
    """A 2-char digraph 'تناتناتنا...' must be collapsed."""
    inp = "تنا" * 80
    out = clean_asr_repetition_noise(inp)
    # Output must not be hundreds of chars long.
    assert len(out) <= 30, f"digraph loop survived: {out!r}"


def test_collapses_period_separated_loop():
    """The 'تساعدتنا.تساعدتنا....' style loop the user reported."""
    inp = ".تساعدتنا" * 40
    out = clean_asr_repetition_noise(inp)
    assert len(out) <= 80, f"period-separated loop survived (len={len(out)}): {out!r}"


def test_preserves_normal_arabic_prose():
    """Cleanup must NOT mangle real text without repetition."""
    inp = (
        "الذكاء الاصطناعي مجال متطور بسرعة كبيرة. "
        "يستخدم في الطب والتعليم والصناعة. "
        "يساعد على حل مشاكل معقدة بكفاءة."
    )
    out = clean_asr_repetition_noise(inp)
    # All informative tokens must survive.
    for word in ["الذكاء", "الاصطناعي", "الطب", "التعليم", "الصناعة"]:
        assert word in out, f"normal prose was mangled — missing {word!r}: {out}"


def test_preserves_normal_english_prose():
    """Cleanup must work on English too (the cleanup is script-agnostic)."""
    inp = "Artificial intelligence is transforming healthcare and education."
    out = clean_asr_repetition_noise(inp)
    for word in ["Artificial", "intelligence", "healthcare", "education"]:
        assert word.lower() in out.lower(), f"english prose mangled, missing {word!r}: {out}"


def test_handles_empty_input():
    assert clean_asr_repetition_noise("") == ""
    assert clean_asr_repetition_noise(None) == ""  # type: ignore[arg-type]


# ── looks_repetitive_or_low_information ─────────────────────────────


def test_quality_gate_flags_pure_loop():
    assert looks_repetitive_or_low_information("ه" * 200) is True


def test_quality_gate_flags_summary_garbage():
    """The exact summary the user reported as garbage must be flagged."""
    garbage = "ككهههههوهههوههههاههههمههه بههههيههههك"
    assert looks_repetitive_or_low_information(garbage) is True


def test_quality_gate_passes_normal_text():
    text = (
        "اليوم سنتحدث عن الذكاء الاصطناعي وتطبيقاته في التعليم. "
        "نناقش أيضاً تأثيره على سوق العمل."
    )
    assert looks_repetitive_or_low_information(text) is False


def test_quality_gate_passes_normal_english_text():
    text = (
        "Today we discuss artificial intelligence and its applications in education. "
        "We also explore its impact on the labor market."
    )
    assert looks_repetitive_or_low_information(text) is False


# ── detect_script_language ─────────────────────────────────────────


def test_detect_script_language_arabic():
    assert detect_script_language("الذكاء الاصطناعي") == "ar"


def test_detect_script_language_english():
    assert detect_script_language("Artificial intelligence") == "en"


def test_detect_script_language_mixed():
    assert detect_script_language("AI الذكاء الاصطناعي is great") in {"mixed", "ar", "en"}


def test_detect_script_language_empty():
    assert detect_script_language("") == "unknown"
    assert detect_script_language("   123 !!!   ") == "unknown"
