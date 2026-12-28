"""Application configuration for VerityAI."""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or defaults."""

    app_name: str = "VerityAI"
    app_version: str = "0.1.0-phase1"
    host: str = "127.0.0.1"
    port: int = 8000

    # Storage & Database
    data_dir: Path = BASE_DIR / "data"
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    thumbnail_dir: Path = BASE_DIR / "data" / "thumbnails"
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'verityai.db').as_posix()}"

    # Security & Resource Limits
    max_upload_bytes: int = 500 * 1024 * 1024  # 500 MB
    max_duration_seconds: float = 300.0  # 5 min
    job_timeout_seconds: float = 90.0
    allowed_extensions: tuple[str, ...] = (".mp4", ".mov", ".webm", ".mkv", ".avi")
    max_workers: int = 2
    stage2_concurrency: int = 2

    # Optional authentication & rate limiting (enable before exposing beyond localhost)
    api_key: Optional[str] = None
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 120
    upload_rate_limit_per_minute: int = 20

    # Optional remote/Colab GPU worker hook (Mode B)
    remote_gpu_worker_url: Optional[str] = None
    remote_gpu_api_key: Optional[str] = None

    # Model class index overrides (Deep-Fake-Detector-v2: 1=Deepfake; ai-image-detect-distilled: 0=fake)
    deepfake_fake_class_index: int = 1
    aigen_fake_class_index: int = 0

    # CORS for local Next.js dev server
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    model_config = SettingsConfigDict(env_prefix="VERITY_", env_file=".env", extra="ignore")


settings = Settings()


def ensure_directories() -> None:
    """Create required local storage directories if they do not exist."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.thumbnail_dir.mkdir(parents=True, exist_ok=True)
