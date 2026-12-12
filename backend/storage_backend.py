"""Private audio/stem/report storage abstraction supporting local isolation and S3-compatible targets."""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from core.config import AppConfig, get_config


class StorageSecurityError(ValueError):
    """Raised when path traversal or unauthorized storage access is attempted."""


class PrivateStorageBackend(ABC):
    """Unified private artifact storage contract without public-by-default URLs."""

    @abstractmethod
    def save_bytes(self, owner_id: str, category: str, extension: str, data: bytes) -> tuple[str, str, int]:
        """Store bytes privately returning (storage_key, sha256, size_bytes)."""

    @abstractmethod
    def read_bytes(self, owner_id: str, storage_key: str) -> bytes:
        """Read bytes only if owned by owner_id and valid."""

    @abstractmethod
    def resolve_local_path(self, owner_id: str, storage_key: str) -> Path:
        """Return safe local path for audio/DSP processing inside workers."""

    @abstractmethod
    def delete_key(self, owner_id: str, storage_key: str) -> bool:
        """Delete a single object key owned by owner_id."""

    @abstractmethod
    def delete_user_tree(self, owner_id: str) -> int:
        """Remove all stored artifacts belonging to owner_id."""


class LocalPrivateStorage(PrivateStorageBackend):
    """Strict per-user local directory storage preventing traversal and cross-user leakage."""

    _ALLOWED_CATEGORIES = {"original", "normalized", "stems", "reports", "subtitles"}

    def __init__(self, root: Optional[Path] = None, config: Optional[AppConfig] = None) -> None:
        cfg = config or get_config()
        self.root = (root or cfg.private_storage_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_owner_dir(self, owner_id: str) -> Path:
        clean_uid = "".join(c for c in str(owner_id) if c.isalnum() or c in "-_")
        if not clean_uid or clean_uid != str(owner_id):
            raise StorageSecurityError("Invalid owner identifier.")
        target = (self.root / "users" / clean_uid).resolve()
        if not target.is_relative_to(self.root):
            raise StorageSecurityError("Owner directory traversal rejected.")
        return target

    def _resolve_verified(self, owner_id: str, storage_key: str) -> Path:
        owner_dir = self._safe_owner_dir(owner_id)
        if not storage_key or ".." in Path(storage_key).parts or Path(storage_key).is_absolute():
            raise StorageSecurityError("Unsafe storage key rejected.")
        candidate = (self.root / storage_key).resolve()
        if not candidate.is_relative_to(owner_dir):
            raise StorageSecurityError("Cross-user or directory-traversal storage access rejected.")
        return candidate

    def save_bytes(self, owner_id: str, category: str, extension: str, data: bytes) -> tuple[str, str, int]:
        cat = category.strip().lower()
        if cat not in self._ALLOWED_CATEGORIES:
            raise StorageSecurityError(f"Unsupported storage category '{category}'.")
        ext = "".join(c for c in extension.lower() if c.isalnum()) or "bin"
        owner_dir = self._safe_owner_dir(owner_id)
        dest_dir = owner_dir / cat
        dest_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{secrets.token_hex(16)}.{ext}"
        dest = (dest_dir / filename).resolve()
        if not dest.is_relative_to(owner_dir):
            raise StorageSecurityError("Target write path escaped owner sandbox.")
        dest.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        storage_key = dest.relative_to(self.root).as_posix()
        return storage_key, digest, len(data)

    def read_bytes(self, owner_id: str, storage_key: str) -> bytes:
        target = self._resolve_verified(owner_id, storage_key)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError("Stored private artifact not found.")
        return target.read_bytes()

    def resolve_local_path(self, owner_id: str, storage_key: str) -> Path:
        target = self._resolve_verified(owner_id, storage_key)
        if not target.exists():
            raise FileNotFoundError("Stored private artifact not found.")
        return target

    def delete_key(self, owner_id: str, storage_key: str) -> bool:
        try:
            target = self._resolve_verified(owner_id, storage_key)
        except StorageSecurityError:
            return False
        if target.exists() and target.is_file():
            target.unlink(missing_ok=True)
            return True
        return False

    def delete_user_tree(self, owner_id: str) -> int:
        owner_dir = self._safe_owner_dir(owner_id)
        if not owner_dir.exists():
            return 0
        count = sum(1 for p in owner_dir.rglob("*") if p.is_file())
        shutil.rmtree(owner_dir, ignore_errors=True)
        return count


class S3PrivateStorageStub(PrivateStorageBackend):
    """Interface placeholder for private S3-compatible buckets with short-lived presigned URLs."""

    def __init__(self, bucket: Optional[str] = None) -> None:
        self.bucket = bucket or os.getenv("S3_PRIVATE_BUCKET", "")

    def _err(self) -> RuntimeError:
        return RuntimeError(
            "S3 object storage backend is not configured in local development mode; set STORAGE_BACKEND=local."
        )

    def save_bytes(self, owner_id: str, category: str, extension: str, data: bytes) -> tuple[str, str, int]:
        raise self._err()

    def read_bytes(self, owner_id: str, storage_key: str) -> bytes:
        raise self._err()

    def resolve_local_path(self, owner_id: str, storage_key: str) -> Path:
        raise self._err()

    def delete_key(self, owner_id: str, storage_key: str) -> bool:
        raise self._err()

    def delete_user_tree(self, owner_id: str) -> int:
        raise self._err()


def get_private_storage(config: Optional[AppConfig] = None) -> PrivateStorageBackend:
    cfg = config or get_config()
    if cfg.storage_backend.strip().lower() == "s3":
        return S3PrivateStorageStub()
    return LocalPrivateStorage(config=cfg)
