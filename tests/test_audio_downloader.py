"""Tests for URL handling in the audio downloader."""

from src.utils.audio_downloader import AudioDownloader


def test_normalize_youtube_shorts_url_strips_tracking_params(tmp_path):
    downloader = AudioDownloader(output_dir=tmp_path)

    normalized = downloader.normalize_url(
        "https://youtube.com/shorts/kag32EM5fno?si=KEgAaf_wGsHjgDIU"
    )

    assert normalized == "https://www.youtube.com/watch?v=kag32EM5fno"


def test_normalize_youtu_be_share_url(tmp_path):
    downloader = AudioDownloader(output_dir=tmp_path)

    normalized = downloader.normalize_url("https://youtu.be/kag32EM5fno?si=abc")

    assert normalized == "https://www.youtube.com/watch?v=kag32EM5fno"


def test_duration_seconds_tolerates_missing_duration():
    assert AudioDownloader._duration_seconds(None) == 0
    assert AudioDownloader._duration_seconds("42.7") == 42


def test_valid_url_requires_hostname(tmp_path):
    downloader = AudioDownloader(output_dir=tmp_path)

    assert downloader._is_valid_url("https://youtube.com/watch?v=kag32EM5fno")
    assert not downloader._is_valid_url("https:///watch?v=kag32EM5fno")
