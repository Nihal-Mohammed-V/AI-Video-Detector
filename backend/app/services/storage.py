"""Safe file upload, filename sanitization, SHA-256 hashing, and cleanup."""

import hashlib
import re
import shutil
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

from app.config import settings

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str | None) -> str:
    """Return a safe basename without directory traversal characters."""
    raw = Path(filename or "upload.mp4").name
    cleaned = _SAFE_NAME_RE.sub("_", raw).strip("._")
    return cleaned or "upload.mp4"


async def save_upload_file(upload: UploadFile) -> tuple[str, Path, str, int]:
    """Stream an uploaded video to disk, enforcing extension and size limits.

    Returns:
        (safe_filename, stored_path, sha256_hex, size_bytes)
    """
    safe_name = sanitize_filename(upload.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(settings.allowed_extensions)}",
        )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = settings.upload_dir / f"{uuid.uuid4()}_{safe_name}"
    hasher = hashlib.sha256()
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB

    try:
        with target_path.open("wb") as out_file:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds max upload limit of {settings.max_upload_bytes // (1024 * 1024)} MB.",
                    )
                hasher.update(chunk)
                out_file.write(chunk)
    except Exception:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return safe_name, target_path, hasher.hexdigest(), total_bytes


def delete_video_artifacts(stored_path: str, video_id: str) -> None:
    """Remove uploaded video file and its extracted thumbnails."""
    video_file = Path(stored_path)
    if video_file.exists():
        video_file.unlink(missing_ok=True)

    thumb_dir = settings.thumbnail_dir / video_id
    if thumb_dir.exists():
        shutil.rmtree(thumb_dir, ignore_errors=True)
