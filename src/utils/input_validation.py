"""
Input validation and sanitization.

Validates user inputs to prevent injection, buffer overflows, and other security issues.
Includes hardened validation for audio uploads and URL inputs to prevent abuse vectors.
"""

import logging
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Hard limits for audio input
MAX_AUDIO_FILE_SIZE_MB = 500
MAX_AUDIO_DURATION_SECONDS = 7200  # 2 hours

# Audio extensions
_AUDIO_EXTS = {
    ".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".wma",
    ".opus", ".amr", ".aiff", ".aif", ".alac", ".ac3", ".mka",
}
# Video extensions (audio track is extracted via ffmpeg)
_VIDEO_EXTS = {
    ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".3gp", ".flv",
    ".wmv", ".mpg", ".mpeg", ".ts", ".mts",
}
ALLOWED_AUDIO_EXTENSIONS = _AUDIO_EXTS | _VIDEO_EXTS
ALLOWED_URL_SCHEMES = {"http", "https"}
ALLOWED_AUDIO_MIMES = {
    "audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3",
    "audio/flac", "audio/x-flac",
    "audio/ogg", "audio/x-ogg", "audio/opus",
    "audio/x-m4a", "audio/m4a", "audio/mp4", "audio/aac",
    "audio/x-aac", "audio/wma", "audio/x-ms-wma",
    "audio/amr", "audio/3gpp",
    # Video MIMEs — audio is extracted via ffmpeg
    "video/mp4", "video/quicktime", "video/x-matroska", "video/webm",
    "video/x-msvideo", "video/3gpp", "video/x-flv", "video/x-ms-wmv",
    "video/mpeg", "video/mp2t",
    "video/mp4",  # common container for audio
}
BLOCKED_URL_HOSTNAMES = {
    "localhost", "127.0.0.1", "0.0.0.0", "::1",
    "169.254.169.254",  # cloud metadata endpoint
}


class InputValidationError(Exception):
    """Raised when input validation fails."""


def validate_audio_path(path: str) -> Path:
    """
    Validate that a path points to a valid audio file.

    Parameters
    ----------
    path : str
        Path to audio file.

    Returns
    -------
    Path
        Validated path object.

    Raises
    ------
    InputValidationError
        If path is invalid or file doesn't exist.
    """
    if not path or not isinstance(path, (str, Path)):
        raise InputValidationError("Audio path must be a non-empty string or Path")

    path_obj = Path(path)

    # Prevent path traversal
    if ".." in str(path_obj):
        raise InputValidationError("Path traversal not allowed")

    # Check file exists
    if not path_obj.exists():
        raise InputValidationError(f"File does not exist: {path}")

    # Check it's a file (not directory)
    if not path_obj.is_file():
        raise InputValidationError(f"Path is not a file: {path}")

    # Check audio extension
    valid_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
    if path_obj.suffix.lower() not in valid_extensions:
        raise InputValidationError(
            f"Invalid audio format: {path_obj.suffix}. Supported: {valid_extensions}"
        )

    # Check file size (prevent extremely large files)
    file_size_mb = path_obj.stat().st_size / (1024 * 1024)
    if file_size_mb > 500:  # 500 MB limit
        raise InputValidationError(
            f"Audio file too large: {file_size_mb:.1f}MB (max 500MB)"
        )

    logger.debug("Audio path validated: %s (%.1fMB)", path_obj, file_size_mb)
    return path_obj


def validate_text_input(text: str, max_length: int = 10000) -> str:
    """
    Validate and sanitize text input.

    Parameters
    ----------
    text : str
        Input text.
    max_length : int
        Maximum allowed length in characters.

    Returns
    -------
    str
        Sanitized text.

    Raises
    ------
    InputValidationError
        If text is invalid.
    """
    if text is None:
        raise InputValidationError("Text input cannot be None")

    if not isinstance(text, str):
        raise InputValidationError("Text input must be a string")

    text = text.strip()

    if not text:
        raise InputValidationError("Text input cannot be empty")

    if len(text) > max_length:
        raise InputValidationError(
            f"Text too long: {len(text)} characters (max {max_length})"
        )

    # Remove potential control characters (except newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    logger.debug("Text input validated: %d characters", len(text))
    return text


def validate_search_query(query: str, max_length: int = 500) -> str:
    """
    Validate search query input.

    Parameters
    ----------
    query : str
        Search query.
    max_length : int
        Maximum query length.

    Returns
    -------
    str
        Validated query.
    """
    query = validate_text_input(query, max_length)

    # Additional check for very short queries
    if len(query) < 2:
        raise InputValidationError("Search query too short (min 2 characters)")

    return query


def validate_top_k(top_k: int, min_k: int = 1, max_k: int = 100) -> int:
    """
    Validate top_k parameter for search.

    Parameters
    ----------
    top_k : int
        Number of results to return.
    min_k : int
        Minimum allowed value.
    max_k : int
        Maximum allowed value.

    Returns
    -------
    int
        Validated top_k.
    """
    if not isinstance(top_k, int):
        raise InputValidationError("top_k must be an integer")

    if top_k < min_k or top_k > max_k:
        raise InputValidationError(f"top_k must be between {min_k} and {max_k}")

    return top_k


def validate_model_id(model_id: str, allowed_ids: Optional[list] = None) -> str:
    """
    Validate model ID against allowed list.

    Parameters
    ----------
    model_id : str
        Model ID to validate.
    allowed_ids : list, optional
        List of allowed model IDs. If None, any ID is allowed.

    Returns
    -------
    str
        Validated model ID.
    """
    if not model_id or not isinstance(model_id, str):
        raise InputValidationError("Model ID must be a non-empty string")

    if allowed_ids and model_id not in allowed_ids:
        raise InputValidationError(
            f"Model ID '{model_id}' not in allowed list: {allowed_ids}"
        )

    # Basic format check (should look like org/model-name)
    if "/" not in model_id:
        logger.warning("Model ID missing org prefix: %s", model_id)

    return model_id


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename for safe filesystem usage.

    Parameters
    ----------
    filename : str
        Original filename.

    Returns
    -------
    str
        Sanitized filename.
    """
    # Remove path separators
    filename = filename.replace("/", "_").replace("\\", "_")

    # Remove special characters
    filename = re.sub(r'[<>:"|?*]', "", filename)

    # Limit length
    if len(filename) > 255:
        name, ext = Path(filename).stem, Path(filename).suffix
        filename = name[:250] + ext

    return filename


def validate_directory_path(path: str, must_exist: bool = False) -> Path:
    """
    Validate a directory path.

    Parameters
    ----------
    path : str
        Directory path.
    must_exist : bool
        If True, directory must exist.

    Returns
    -------
    Path
        Validated path object.
    """
    if not path or not isinstance(path, (str, Path)):
        raise InputValidationError("Directory path must be a non-empty string or Path")

    path_obj = Path(path)

    # Prevent path traversal
    if ".." in str(path_obj):
        raise InputValidationError("Path traversal not allowed")

    if must_exist and not path_obj.exists():
        raise InputValidationError(f"Directory does not exist: {path}")

    if must_exist and not path_obj.is_dir():
        raise InputValidationError(f"Path is not a directory: {path}")

    return path_obj


def validate_audio_upload(
    filename: str,
    content_type: Optional[str] = None,
    content_length: Optional[int] = None,
) -> str:
    """
    Validate an uploaded audio file before processing.

    Checks filename extension, MIME type (if provided), and content length
    to prevent abuse via oversized or malformed uploads.

    Parameters
    ----------
    filename : str
        Original filename from the upload.
    content_type : str, optional
        MIME type from the upload headers.
    content_length : int, optional
        Content-Length header value in bytes.

    Returns
    -------
    str
        Sanitized filename.

    Raises
    ------
    InputValidationError
        If validation fails.
    """
    if not filename:
        raise InputValidationError("Filename must not be empty")

    filename = sanitize_filename(filename)
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise InputValidationError(
            f"Invalid audio format: '{ext}'. Supported: {sorted(ALLOWED_AUDIO_EXTENSIONS)}"
        )

    if content_type is not None:
        # Sniff MIME — allow if it starts with audio/ or is video/mp4
        mime_base = (content_type or "").split(";")[0].strip().lower()
        if mime_base and mime_base not in ALLOWED_AUDIO_MIMES:
            # Be lenient: some browsers send application/octet-stream
            if mime_base != "application/octet-stream":
                logger.warning(
                    "Suspicious MIME type '%s' for audio file '%s'", content_type, filename
                )

    if content_length is not None:
        size_mb = content_length / (1024 * 1024)
        if size_mb > MAX_AUDIO_FILE_SIZE_MB:
            raise InputValidationError(
                f"Upload too large: {size_mb:.1f}MB (max {MAX_AUDIO_FILE_SIZE_MB}MB)"
            )

    logger.debug("Audio upload validated: %s", filename)
    return filename


def validate_url_input(
    url: str,
    max_length: int = 2048,
    allowed_schemes: Optional[set] = None,
) -> str:
    """
    Validate a URL input for audio download (yt-dlp source).

    Prevents SSRF by blocking internal hostnames, enforces HTTPS preference,
    and caps URL length to prevent DoS.

    Parameters
    ----------
    url : str
        URL to validate.
    max_length : int
        Maximum URL length.
    allowed_schemes : set, optional
        Allowed URL schemes. Defaults to http/https.

    Returns
    -------
    str
        Validated URL.

    Raises
    ------
    InputValidationError
        If URL is invalid or potentially dangerous.
    """
    if not url or not isinstance(url, str):
        raise InputValidationError("URL must be a non-empty string")

    url = url.strip()

    if len(url) > max_length:
        raise InputValidationError(f"URL too long: {len(url)} chars (max {max_length})")

    schemes = allowed_schemes or ALLOWED_URL_SCHEMES

    try:
        parsed = urlparse(url)
    except Exception as exc:
        raise InputValidationError(f"Malformed URL: {exc}") from exc

    if parsed.scheme.lower() not in schemes:
        raise InputValidationError(
            f"URL scheme '{parsed.scheme}' not allowed. Use: {schemes}"
        )

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise InputValidationError("URL must include a valid hostname")

    if hostname in BLOCKED_URL_HOSTNAMES:
        raise InputValidationError(
            f"URL hostname '{hostname}' is blocked (SSRF protection)"
        )

    # Block private IP ranges (10.x, 172.16-31.x, 192.168.x)
    if hostname:
        import ipaddress
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local:
                raise InputValidationError(
                    f"URL points to private/reserved IP: {hostname}"
                )
        except ValueError:
            pass  # Not an IP — likely a domain name, which is fine

    logger.debug("URL validated: %s", url)
    return url
