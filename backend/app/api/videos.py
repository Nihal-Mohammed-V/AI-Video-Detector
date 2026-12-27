"""Video upload, listing, metadata, and thumbnail endpoints."""

from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.models import AnalysisJob, Video
from app.schemas import JobOut, UploadAndAnalyzeResponse, VideoOut
from app.services.media import extract_metadata_and_thumbnails
from app.services.storage import delete_video_artifacts, save_upload_file
from app.services.worker import job_manager

router = APIRouter(prefix="/api/videos", tags=["videos"])


@router.post("/upload", response_model=UploadAndAnalyzeResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    mode: str = Form("local"),
    db: Session = Depends(get_db),
) -> UploadAndAnalyzeResponse:
    """Upload a video, extract metadata + first 3 frames, and queue an analysis job."""
    if mode not in ("local", "hybrid_gpu"):
        raise HTTPException(status_code=400, detail="mode must be 'local' or 'hybrid_gpu'.")

    safe_name, stored_path, sha256_hash, size_bytes = await save_upload_file(file)
    video_id = str(uuid.uuid4())

    try:
        metadata, thumbnails = extract_metadata_and_thumbnails(stored_path, video_id, max_frames=3)
    except Exception as exc:
        delete_video_artifacts(str(stored_path), video_id)
        raise HTTPException(status_code=422, detail=f"Failed to decode video with PyAV: {exc}") from exc

    if metadata.duration_seconds and metadata.duration_seconds > settings.max_duration_seconds:
        delete_video_artifacts(str(stored_path), video_id)
        raise HTTPException(
            status_code=400,
            detail=f"Video duration ({metadata.duration_seconds:.1f}s) exceeds limit of {settings.max_duration_seconds:.0f}s.",
        )

    video = Video(
        id=video_id,
        original_filename=safe_name,
        stored_path=str(stored_path),
        sha256_hash=sha256_hash,
        file_size_bytes=size_bytes,
        container_format=metadata.container_format,
        video_codec=metadata.video_codec,
        audio_codec=metadata.audio_codec,
        duration_seconds=metadata.duration_seconds,
        fps=metadata.fps,
        width=metadata.width,
        height=metadata.height,
        frame_count=metadata.frame_count,
        bit_rate=metadata.bit_rate,
        raw_metadata=metadata.raw_metadata,
        thumbnails=thumbnails,
    )
    job = AnalysisJob(video_id=video.id, mode=mode, status="queued", stage="queued", progress=0.0)
    db.add(video)
    db.add(job)
    db.commit()
    db.refresh(video)
    db.refresh(job)

    job_manager.enqueue(job.id)

    return UploadAndAnalyzeResponse(
        video=VideoOut.model_validate(video),
        job=JobOut.model_validate(job),
    )


@router.get("", response_model=list[VideoOut])
def list_videos(db: Session = Depends(get_db)) -> list[VideoOut]:
    """List uploaded videos ordered by newest first."""
    rows = db.scalars(select(Video).order_by(Video.created_at.desc())).all()
    return [VideoOut.model_validate(v) for v in rows]


def _validate_uuid(val: str) -> str:
    try:
        return str(uuid.UUID(val))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid UUID identifier.") from exc


@router.get("/{video_id}", response_model=VideoOut)
def get_video(video_id: str, db: Session = Depends(get_db)) -> VideoOut:
    """Get a single video and its extracted metadata."""
    video_id = _validate_uuid(video_id)
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    return VideoOut.model_validate(video)


@router.get("/{video_id}/thumbnails/{filename}")
def get_thumbnail(video_id: str, filename: str) -> FileResponse:
    """Serve an extracted frame thumbnail safely."""
    video_id = _validate_uuid(video_id)
    safe_name = Path(filename).name
    thumb_path = (settings.thumbnail_dir / video_id / safe_name).resolve()
    base_dir = (settings.thumbnail_dir / video_id).resolve()
    if not str(thumb_path).startswith(str(base_dir)) or not thumb_path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found.")
    return FileResponse(thumb_path, media_type="image/jpeg")


@router.get("/{video_id}/stream")
def stream_video(video_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Stream the uploaded video file for investigator timeline playback."""
    video_id = _validate_uuid(video_id)
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    file_path = Path(video.stored_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Stored video file not found.")
    return FileResponse(file_path, filename=video.original_filename)


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_video(video_id: str, db: Session = Depends(get_db)) -> None:
    """Delete a video, its jobs, and its stored artifacts."""
    video_id = _validate_uuid(video_id)
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    stored_path = video.stored_path
    db.delete(video)
    db.commit()
    delete_video_artifacts(stored_path, video_id)
