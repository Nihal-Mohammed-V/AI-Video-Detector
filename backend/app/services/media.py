"""PyAV-based video metadata extraction and first-3-frame thumbnailing."""

from pathlib import Path
from typing import Any

import av
from PIL import Image

from app.config import settings
from app.schemas import VideoMetadataOut


def _safe_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_metadata_and_thumbnails(
    video_path: Path, video_id: str, max_frames: int = 3
) -> tuple[VideoMetadataOut, list[str]]:
    """Inspect container/stream metadata and decode the first N frames as JPEG thumbnails."""
    thumb_dir = settings.thumbnail_dir / video_id
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_urls: list[str] = []

    with av.open(str(video_path)) as container:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            raise ValueError("No video stream found in uploaded file.")

        audio_stream = next((s for s in container.streams if s.type == "audio"), None)

        duration_sec: float | None = None
        if container.duration is not None:
            duration_sec = round(float(container.duration) / av.time_base, 3)
        elif video_stream.duration is not None and video_stream.time_base is not None:
            duration_sec = round(float(video_stream.duration * video_stream.time_base), 3)

        fps = _safe_float(video_stream.average_rate or video_stream.base_rate)
        if fps is not None:
            fps = round(fps, 3)

        frame_count = video_stream.frames if video_stream.frames and video_stream.frames > 0 else None
        if frame_count is None and duration_sec and fps:
            frame_count = int(round(duration_sec * fps))

        raw_metadata: dict[str, Any] = {
            "container_tags": dict(container.metadata or {}),
            "video_stream": {
                "codec_name": video_stream.codec_context.name,
                "pix_fmt": video_stream.codec_context.pix_fmt,
                "time_base": str(video_stream.time_base),
                "sample_aspect_ratio": str(video_stream.sample_aspect_ratio)
                if video_stream.sample_aspect_ratio
                else None,
                "tags": dict(video_stream.metadata or {}),
            },
            "audio_stream": {
                "codec_name": audio_stream.codec_context.name,
                "sample_rate": audio_stream.codec_context.sample_rate,
                "channels": audio_stream.codec_context.channels,
                "tags": dict(audio_stream.metadata or {}),
            }
            if audio_stream
            else None,
        }

        metadata = VideoMetadataOut(
            container_format=container.format.name if container.format else None,
            video_codec=video_stream.codec_context.name,
            audio_codec=audio_stream.codec_context.name if audio_stream else None,
            duration_seconds=duration_sec,
            fps=fps,
            width=video_stream.codec_context.width,
            height=video_stream.codec_context.height,
            frame_count=frame_count,
            bit_rate=container.bit_rate,
            raw_metadata=raw_metadata,
        )

        # Decode the first `max_frames` frames for Phase 1 visual preview
        for idx, frame in enumerate(container.decode(video=0)):
            if idx >= max_frames:
                break
            img: Image.Image = frame.to_image()
            img.thumbnail((640, 640))
            out_name = f"frame_{idx}.jpg"
            out_path = thumb_dir / out_name
            img.save(out_path, format="JPEG", quality=85)
            thumbnail_urls.append(f"/api/videos/{video_id}/thumbnails/{out_name}")

    return metadata, thumbnail_urls
