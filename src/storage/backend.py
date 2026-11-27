"""
Object storage abstraction for audio, transcripts, indexes, and artifacts.

Provides a uniform interface over local filesystem and S3/GCS so the
pipeline never hard-codes storage paths.  Switch backends via the
STORAGE_BACKEND env var (``local`` | ``s3``).
"""

import logging
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO, Optional

from config.settings import StorageConfig, get_config

logger = logging.getLogger(__name__)


class StorageBackend(ABC):
    """Abstract base for object storage operations."""

    @abstractmethod
    def put(self, key: str, data: bytes) -> str:
        """Store *data* under *key*. Returns the storage URI/path."""

    @abstractmethod
    def put_file(self, local_path: str | Path, key: str) -> str:
        """Upload a local file to *key*. Returns the storage URI/path."""

    @abstractmethod
    def get(self, key: str) -> bytes:
        """Retrieve object content as bytes."""

    @abstractmethod
    def get_file(self, key: str, local_path: str | Path) -> str:
        """Download object to a local file. Returns the local path."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check whether *key* exists."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete *key*."""

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        """List keys under *prefix*."""

    @abstractmethod
    def url(self, key: str, expires: int = 3600) -> str:
        """Return a URL for *key* (signed URL for S3, file:// for local)."""


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage backend."""

    def __init__(self, config: StorageConfig | None = None):
        self._config = config or get_config().storage
        self._base = Path(self._config.local_base_path)
        self._base.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        path = (self._base / key).resolve()
        # Prevent path traversal outside base
        if not str(path).startswith(str(self._base.resolve())):
            raise ValueError(f"Key escapes storage root: {key}")
        return path

    def put(self, key: str, data: bytes) -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        logger.debug("Stored %s (%d bytes)", key, len(data))
        return str(path)

    def put_file(self, local_path: str | Path, key: str) -> str:
        src = Path(local_path)
        dst = self._resolve(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        logger.debug("Copied %s → %s", src, dst)
        return str(dst)

    def get(self, key: str) -> bytes:
        path = self._resolve(key)
        return path.read_bytes()

    def get_file(self, key: str, local_path: str | Path) -> str:
        src = self._resolve(key)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        return str(dst)

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def delete(self, key: str) -> None:
        path = self._resolve(key)
        if path.exists():
            path.unlink()

    def list_keys(self, prefix: str = "") -> list[str]:
        base = self._resolve(prefix) if prefix else self._base
        if not base.exists():
            return []
        if base.is_file():
            return [str(base.relative_to(self._base))]
        return [
            str(p.relative_to(self._base))
            for p in base.rglob("*")
            if p.is_file()
        ]

    def url(self, key: str, expires: int = 3600) -> str:
        return f"file://{self._resolve(key)}"


class S3StorageBackend(StorageBackend):
    """S3 / GCS (S3-compatible) storage backend via boto3."""

    def __init__(self, config: StorageConfig | None = None):
        self._config = config or get_config().storage
        if not self._config.bucket_name:
            raise ValueError("STORAGE_BUCKET must be set for S3 backend")

        import boto3  # type: ignore

        kwargs = {}
        if self._config.endpoint_url:
            kwargs["endpoint_url"] = self._config.endpoint_url
        if self._config.region:
            kwargs["region_name"] = self._config.region
        if self._config.access_key:
            kwargs["aws_access_key_id"] = self._config.access_key
        if self._config.secret_key:
            kwargs["aws_secret_access_key"] = self._config.secret_key

        self._s3 = boto3.client("s3", **kwargs)
        self._bucket = self._config.bucket_name

    def put(self, key: str, data: bytes) -> str:
        self._s3.put_object(Bucket=self._bucket, Key=key, Body=data)
        return f"s3://{self._bucket}/{key}"

    def put_file(self, local_path: str | Path, key: str) -> str:
        self._s3.upload_file(str(local_path), self._bucket, key)
        return f"s3://{self._bucket}/{key}"

    def get(self, key: str) -> bytes:
        resp = self._s3.get_object(Bucket=self._bucket, Key=key)
        return resp["Body"].read()

    def get_file(self, key: str, local_path: str | Path) -> str:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self._bucket, key, str(dst))
        return str(dst)

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception:
            return False

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self._bucket, Key=key)

    def list_keys(self, prefix: str = "") -> list[str]:
        paginator = self._s3.get_paginator("list_objects_v2")
        keys = []
        for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def url(self, key: str, expires: int = 3600) -> str:
        return self._s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=expires,
        )


def get_storage_backend(config: StorageConfig | None = None) -> StorageBackend:
    """Factory: return the configured storage backend."""
    cfg = config or get_config().storage
    if cfg.backend == "s3":
        return S3StorageBackend(cfg)
    if cfg.backend == "gcs":
        # GCS uses S3-compatible API via endpoint_url
        return S3StorageBackend(cfg)
    return LocalStorageBackend(cfg)
