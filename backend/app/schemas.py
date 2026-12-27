"""Pydantic schemas for VerityAI API."""

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict


class VideoMetadataOut(BaseModel):
    """Technical metadata extracted from the video."""

    container_format: Optional[str] = None
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    frame_count: Optional[int] = None
    bit_rate: Optional[int] = None
    raw_metadata: dict[str, Any] = {}


class VideoOut(BaseModel):
    """Video resource returned to clients."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    sha256_hash: str
    file_size_bytes: int
    container_format: Optional[str] = None
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    frame_count: Optional[int] = None
    bit_rate: Optional[int] = None
    raw_metadata: dict[str, Any] = {}
    thumbnails: list[str] = []
    created_at: datetime


class JobCreateRequest(BaseModel):
    """Request payload to start an analysis job."""

    video_id: str
    mode: str = "local"  # local | hybrid_gpu


class JobOut(BaseModel):
    """Analysis job status and results."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    video_id: str
    status: str
    mode: str
    stage: str
    progress: float
    error_message: Optional[str] = None
    preliminary_result: Optional[dict[str, Any]] = None
    final_result: Optional[dict[str, Any]] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class UploadAndAnalyzeResponse(BaseModel):
    """Combined response returned after uploading a video."""

    video: VideoOut
    job: JobOut
