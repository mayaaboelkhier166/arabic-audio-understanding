"""
Tests for Arabic Inverse Text Normalization (ITN).

Covers: units 0-9, tens 10-90, compound hundreds, thousands,
dual forms, compound numbers, ordinals, fractions, and edge cases.
"""

import pytest


class TestITNUnits:
    """Standalone unit words 0-9."""

    @pytest.mark.parametrize("word,expected", [
        ("صفر", "0"),
        ("واحد", "1"),
        ("واحدة", "1"),
        ("اثنان", "2"),
        ("اثنين", "2"),
        ("ثلاثة", "3"),
        ("أربعة", "4"),
        ("خمسة", "5"),
        ("ستة", "6"),
        ("سبعة", "7"),
        ("ثمانية", "8"),
        ("تسعة", "9"),
    ])
    def test_unit_word(self, word, expected):
        from src.asr.itn import apply_itn
        result = apply_itn(word)
        assert expected in result, f"apply_itn('{word}') → '{result}', expected '{expected}'"


class TestITNTens:
    """Standalone tens words 10-90."""

    @pytest.mark.parametrize("word,expected", [
        ("عشرة", "10"),
        ("عشرين", "20"),
        ("ثلاثين", "30"),
        ("أربعين", "40"),
        ("خمسين", "50"),
        ("ستين", "60"),
        ("سبعين", "70"),
        ("ثمانين", "80"),
        ("تسعين", "90"),
    ])
    def test_ten_word(self, word, expected):
        from src.asr.itn import apply_itn
        result = apply_itn(word)
        assert expected in result, f"apply_itn('{word}') → '{result}', expected '{expected}'"


class TestITNCompoundHundreds:
    """Compound hundreds: خمسمائة = 500."""

    @pytest.mark.parametrize("word,expected", [
        ("مئتان", "200"),
        ("ثلاثمائة", "300"),
        ("أربعمائة", "400"),
        ("خمسمائة", "500"),
        ("ستمائة", "600"),
        ("سبعمائة", "700"),
        ("ثمانمائة", "800"),
        ("تسعمائة", "900"),
        ("مائة", "100"),
    ])
    def test_compound_hundred(self, word, expected):
        from src.asr.itn import apply_itn
        result = apply_itn(word)
        assert expected in result, f"apply_itn('{word}') → '{result}', expected '{expected}'"


class TestITNCompoundNumbers:
    """Compound number phrases — the critical defect-2 test cases."""

    def test_523(self):
        """خمسمائة وثلاثة وعشرين → 523 (not 503 — the old bug)."""
        from src.asr.itn import apply_itn
        result = apply_itn("خمسمائة وثلاثة وعشرين")
        assert "523" in result, f"Expected 523, got: {result}"

    def test_2023(self):
        """ألفين وثلاثة وعشرين → 2023."""
        from src.asr.itn import apply_itn
        result = apply_itn("ألفين وثلاثة وعشرين")
        assert "2023" in result, f"Expected 2023, got: {result}"

    def test_367(self):
        """ثلاثمائة وسبعة وستين → 367."""
        from src.asr.itn import apply_itn
        result = apply_itn("ثلاثمائة وسبعة وستين")
        assert "367" in result, f"Expected 367, got: {result}"

    def test_21(self):
        """واحد وعشرين → 21."""
        from src.asr.itn import apply_itn
        result = apply_itn("واحد وعشرين")
        assert "21" in result, f"Expected 21, got: {result}"

    def test_99(self):
        """تسعة وتسعين → 99."""
        from src.asr.itn import apply_itn
        result = apply_itn("تسعة وتسعين")
        assert "99" in result, f"Expected 99, got: {result}"

    def test_100(self):
        """مائة → 100."""
        from src.asr.itn import apply_itn
        result = apply_itn("مائة")
        assert "100" in result, f"Expected 100, got: {result}"

    def test_101(self):
        """مائة وواحد → 101."""
        from src.asr.itn import apply_itn
        result = apply_itn("مائة وواحد")
        assert "101" in result, f"Expected 101, got: {result}"

    def test_200(self):
        """مئتان → 200."""
        from src.asr.itn import apply_itn
        result = apply_itn("مئتان")
        assert "200" in result, f"Expected 200, got: {result}"

    def test_1000(self):
        """ألف → 1000."""
        from src.asr.itn import apply_itn
        result = apply_itn("ألف")
        assert "1000" in result, f"Expected 1000, got: {result}"

    def test_100000(self):
        """مائة ألف → 100000."""
        from src.asr.itn import apply_itn
        result = apply_itn("مائة ألف")
        assert "100000" in result, f"Expected 100000, got: {result}"

    def test_3000(self):
        """ثلاثة آلاف → 3000."""
        from src.asr.itn import apply_itn
        result = apply_itn("ثلاثة آلاف")
        assert "3000" in result, f"Expected 3000, got: {result}"

    def test_563(self):
        """خمسمائة وثلاثة وستين → 563."""
        from src.asr.itn import apply_itn
        result = apply_itn("خمسمائة وثلاثة وستين")
        assert "563" in result, f"Expected 563, got: {result}"


class TestITNOrdinals:
    """Ordinal number conversion."""

    @pytest.mark.parametrize("word,expected", [
        ("الأول", "1"),
        ("الثاني", "2"),
        ("الثالث", "3"),
        ("الرابع", "4"),
        ("الخامس", "5"),
        ("العاشر", "10"),
    ])
    def test_ordinal(self, word, expected):
        from src.asr.itn import apply_itn
        result = apply_itn(word)
        assert expected in result, f"apply_itn('{word}') → '{result}', expected '{expected}'"

    def test_ordinal_in_context(self):
        """الثالث من مايو → 3 من 5."""
        from src.asr.itn import apply_itn
        result = apply_itn("الثالث من مايو")
        assert "3" in result
        assert "5" in result


class TestITNFractions:
    """Fraction + scale patterns."""

    def test_half_million(self):
        """نصف مليون → 500000."""
        from src.asr.itn import apply_itn
        result = apply_itn("نصف مليون")
        assert "500000" in result, f"Expected 500000, got: {result}"

    def test_quarter_million(self):
        """ربع مليون → 250000."""
        from src.asr.itn import apply_itn
        result = apply_itn("ربع مليون")
        assert "250000" in result, f"Expected 250000, got: {result}"

    def test_half_billion(self):
        """نصف مليار → 500000000."""
        from src.asr.itn import apply_itn
        result = apply_itn("نصف مليار")
        assert "500000000" in result, f"Expected 500000000, got: {result}"


class TestITNWithContext:
    """ITN should preserve non-number words."""

    def test_number_with_currency(self):
        """خمسمائة جنيه → 500 جنيه."""
        from src.asr.itn import apply_itn
        result = apply_itn("خمسمائة جنيه")
        assert "500" in result
        assert "جنيه" in result

    def test_number_with_persons(self):
        """خمسة رجال → 5 رجال (gender not changed, just digitized)."""
        from src.asr.itn import apply_itn
        result = apply_itn("خمسة رجال")
        assert "5" in result
        assert "رجال" in result

    def test_empty_string(self):
        from src.asr.itn import apply_itn
        assert apply_itn("") == ""
        assert apply_itn("  ") == "  "

    def test_no_number_words(self):
        from src.asr.itn import apply_itn
        result = apply_itn("مرحبا بالعالم")
        assert result == "مرحبا بالعالم"


class TestITNWordsToIntDirect:
    """Direct tests of _words_to_int parser for edge cases."""

    def test_single_unit(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["ثلاثة"]) == 3

    def test_ten_plus_unit(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["ثلاثة", "عشرين"]) == 23

    def test_hundred_plus_ten_plus_unit(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["خمسمائة", "ثلاثة", "عشرين"]) == 523

    def test_dual_thousand(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["ألفين"]) == 2000

    def test_thousand_plus_compound(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["ألفين", "ثلاثة", "عشرين"]) == 2023

    def test_unit_times_scale(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["ثلاثة", "آلاف"]) == 3000

    def test_invalid_token_returns_none(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int(["جمل"]) is None

    def test_empty_returns_none(self):
        from src.asr.itn import _words_to_int
        assert _words_to_int([]) is None
