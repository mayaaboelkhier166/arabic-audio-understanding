"""
Audio downloader for various platforms.

Supports downloading audio from:
- YouTube
- Anghami
- Apple Music
- Direct audio URLs
- Any platform supported by yt-dlp
"""

import logging
import re
import shutil
import time
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

logger = logging.getLogger(__name__)


class AudioDownloadError(Exception):
    """Raised when audio download fails."""


class AudioDownloader:
    """
    Download audio from various platforms using yt-dlp.

    Parameters
    ----------
    output_dir : str | Path, optional
        Directory to save downloaded audio files.
    """

    def __init__(self, output_dir: str | Path | None = None):
        self.output_dir = Path(output_dir) if output_dir else Path("data/podcasts/downloads")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._ffmpeg_bin_dir = self._detect_ffmpeg_bin_dir()

    def download_from_url(
        self,
        url: str,
        title: str | None = None,
        max_duration: int = 3600,
    ) -> Path:
        """
        Download audio from a URL.

        Supports YouTube, Anghami, Apple Music, and any platform supported by yt-dlp.

        Parameters
        ----------
        url : str
            URL of the audio content.
        title : str, optional
            Custom title for the downloaded file.
        max_duration : int
            Maximum duration in seconds (default: 1 hour).

        Returns
        -------
        Path
            Path to the downloaded audio file.

        Raises
        ------
        AudioDownloadError
            If download fails.
        """
        try:
            import yt_dlp
        except ImportError:
            raise AudioDownloadError(
                "yt-dlp is required for downloading audio. Install with: pip install yt-dlp"
            )

        normalized_url = self.normalize_url(url)
        if normalized_url != url:
            logger.info("Normalized audio URL: %s -> %s", url, normalized_url)
        url = normalized_url

        logger.info("Downloading audio from: %s", url)

        # Validate URL
        if not self._is_valid_url(url):
            raise AudioDownloadError(f"Invalid URL: {url}")

        ffmpeg_available = self._ffmpeg_bin_dir is not None
        if not ffmpeg_available:
            logger.warning("ffmpeg not found. Falling back to original audio format.")
        else:
            logger.info("Using ffmpeg from: %s", self._ffmpeg_bin_dir)

        safe_title = self._safe_filename(title) if title else None
        output_template = f"{safe_title}.%(ext)s" if safe_title else "%(title)s.%(ext)s"

        # Configure yt-dlp options.
        # Use dict-form outtmpl to stay compatible with newer yt-dlp internals.
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": {"default": str(self.output_dir / output_template)},
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "restrictfilenames": True,
        }
        if ffmpeg_available:
            ydl_opts["postprocessors"] = [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ]
            ydl_opts["ffmpeg_location"] = str(self._ffmpeg_bin_dir)

        # Download
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Get info first
                info = ydl.extract_info(url, download=False)

                if not info:
                    raise AudioDownloadError(f"Could not retrieve info from URL: {url}")

                # Check duration
                duration = self._duration_seconds(info.get("duration"))
                if max_duration and duration > max_duration:
                    raise AudioDownloadError(
                        f"Audio duration ({duration}s) exceeds maximum ({max_duration}s)"
                    )

                # Download
                download_started_at = time.time()
                ydl.download([url])

                # Resolve downloaded path.
                # prepare_filename gives the pre-processed path (before ffmpeg conversion).
                base_download_path = Path(ydl.prepare_filename(info))
                if ffmpeg_available:
                    downloaded_file = base_download_path.with_suffix(".mp3")
                else:
                    downloaded_file = base_download_path

                if not downloaded_file.exists():
                    # Fallback: find the most recent supported audio file.
                    audio_files = []
                    for ext in ("*.mp3", "*.m4a", "*.webm", "*.opus", "*.wav", "*.mp4"):
                        audio_files.extend(self.output_dir.glob(ext))
                    audio_files = [
                        p for p in audio_files
                        if p.stat().st_mtime >= download_started_at - 2
                    ]
                    if audio_files:
                        downloaded_file = max(audio_files, key=lambda p: p.stat().st_mtime)
                    else:
                        raise AudioDownloadError("Downloaded file not found")

                logger.info("✓ Downloaded to: %s", downloaded_file)
                logger.info("  Duration: %d seconds", duration)
                logger.info("  Size: %.2f MB", downloaded_file.stat().st_size / (1024 * 1024))

                return downloaded_file

        except AudioDownloadError:
            raise
        except Exception as e:
            raise AudioDownloadError(f"Failed to download audio: {e}")

    def _safe_filename(self, value: str) -> str:
        """Make a conservative filename safe for Windows and Unix filesystems."""
        if not value:
            return "audio"
        cleaned = re.sub(r'[<>:"/\\|?*]+', "_", value).strip()
        return cleaned or "audio"

    def normalize_url(self, url: str) -> str:
        """Normalize common share URLs into forms that yt-dlp handles reliably."""
        if not url or not isinstance(url, str):
            return url

        url = url.strip()
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        hostname = hostname.removeprefix("www.").removeprefix("m.")

        if hostname in {"youtube.com", "music.youtube.com", "youtu.be"}:
            video_id = ""
            if hostname == "youtu.be":
                video_id = parsed.path.strip("/").split("/", 1)[0]
            elif parsed.path.startswith("/shorts/"):
                video_id = parsed.path.split("/")[2]

            if video_id and re.match(r"^[A-Za-z0-9_-]{6,}$", video_id):
                return f"https://www.youtube.com/watch?v={video_id}"

            if parsed.path == "/watch":
                query = [
                    (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if k in {"v", "list", "index", "t", "start"}
                ]
                cleaned = parsed._replace(netloc="www.youtube.com", query=urlencode(query), fragment="")
                return urlunparse(cleaned)

        return url

    def _detect_ffmpeg_bin_dir(self) -> Optional[Path]:
        """Find ffmpeg either on PATH or inside the project tools directory."""
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path:
            return Path(ffmpeg_path).resolve().parent

        project_root = Path(__file__).resolve().parents[2]
        tools_dir = project_root / "tools"
        if tools_dir.exists():
            matches = list(tools_dir.glob("**/ffmpeg.exe"))
            if matches:
                return matches[0].resolve().parent

        return None

    def _is_valid_url(self, url: str) -> bool:
        """Basic URL validation."""
        if not url or not isinstance(url, str):
            return False

        if url.startswith("www."):
            url = f"https://{url}"

        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    @staticmethod
    def _duration_seconds(value) -> int:
        """Return a numeric duration; yt-dlp may report None for some URLs."""
        try:
            if value is None:
                return 0
            return int(float(value))
        except (TypeError, ValueError):
            return 0

    def detect_platform(self, url: str) -> str:
        """
        Detect the platform from the URL.

        Parameters
        ----------
        url : str
            URL to analyze.

        Returns
        -------
        str
            Platform name (youtube, anghami, apple_music, or unknown).
        """
        if "youtube.com" in url or "youtu.be" in url:
            return "youtube"
        elif "anghami.com" in url:
            return "anghami"
        elif "music.apple.com" in url or "podcasts.apple.com" in url:
            return "apple_music"
        elif "soundcloud.com" in url:
            return "soundcloud"
        elif "spotify.com" in url:
            return "spotify"
        else:
            return "unknown"

    def cleanup_old_downloads(self, max_age_hours: int = 24):
        """
        Remove downloaded files older than specified hours.

        Parameters
        ----------
        max_age_hours : int
            Maximum age in hours before deletion.
        """
        import time

        current_time = time.time()
        max_age_seconds = max_age_hours * 3600

        for file in self.output_dir.glob("*.mp3"):
            if file.stat().st_mtime < current_time - max_age_seconds:
                try:
                    file.unlink()
                    logger.info("Deleted old download: %s", file.name)
                except Exception as e:
                    logger.warning("Failed to delete %s: %s", file, e)


def download_audio_from_url(
    url: str,
    title: str | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    """
    Convenience function to download audio from a URL.

    Parameters
    ----------
    url : str
        URL of the audio content.
    title : str, optional
        Custom title for the downloaded file.
    output_dir : str | Path, optional
        Directory to save downloaded audio files.

    Returns
    -------
    Path
        Path to the downloaded audio file.
    """
    downloader = AudioDownloader(output_dir=output_dir)
    return downloader.download_from_url(url, title=title)


if __name__ == "__main__":
    # Test the downloader
    import sys

    if len(sys.argv) < 2:
        print("Usage: python audio_downloader.py <URL> [title]")
        sys.exit(1)

    url = sys.argv[1]
    title = sys.argv[2] if len(sys.argv) > 2 else None

    try:
        downloader = AudioDownloader()
        downloaded_path = downloader.download_from_url(url, title=title)
        print(f"Downloaded to: {downloaded_path}")
    except AudioDownloadError as e:
        print(f"Error: {e}")
        sys.exit(1)
