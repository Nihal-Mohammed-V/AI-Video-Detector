"""Fast single-pass PyAV frame sampler for Stage 1 lightweight forensics."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np


@dataclass
class SampledFrame:
    """A decoded and downscaled frame with its timestamp metadata."""

    frame_index: int
    timestamp_sec: float
    rgb: np.ndarray


@dataclass
class SampleBatch:
    """Result of Stage 1 sparse frame sampling."""

    frames: list[SampledFrame] = field(default_factory=list)
    total_decoded_frames: int = 0
    pts_anomalies: list[dict[str, float | str]] = field(default_factory=list)


def sample_video_frames(
    video_path: Path | str,
    max_samples: int = 24,
    max_width: int = 640,
) -> SampleBatch:
    """Decode video in a single pass, sampling up to `max_samples` evenly spaced frames.

    Also inspects presentation timestamps (PTS) across decoded packets/frames for
    non-monotonic jumps or large temporal gaps.
    """
    batch = SampleBatch()

    with av.open(str(video_path)) as container:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        if video_stream is None:
            return batch

        time_base = float(video_stream.time_base) if video_stream.time_base else 1.0 / 30.0
        avg_fps = float(video_stream.average_rate) if video_stream.average_rate else 30.0
        expected_dt = 1.0 / max(avg_fps, 1.0)

        estimated_total = video_stream.frames if video_stream.frames and video_stream.frames > 0 else 0
        if estimated_total == 0 and container.duration is not None:
            dur = float(container.duration) / av.time_base
            estimated_total = max(1, int(round(dur * avg_fps)))

        stride = max(1, estimated_total // max_samples) if estimated_total > max_samples else 1

        prev_ts: Optional[float] = None
        for idx, frame in enumerate(container.decode(video=0)):
            batch.total_decoded_frames += 1
            ts = float(frame.pts * time_base) if frame.pts is not None else idx * expected_dt

            if prev_ts is not None:
                dt = ts - prev_ts
                if dt <= -1e-4:
                    batch.pts_anomalies.append(
                        {"timestamp_sec": round(ts, 3), "type": "non_monotonic_pts", "delta_sec": round(dt, 4)}
                    )
                elif dt > expected_dt * 3.5 and dt > 0.25:
                    batch.pts_anomalies.append(
                        {"timestamp_sec": round(ts, 3), "type": "pts_gap", "delta_sec": round(dt, 4)}
                    )
            prev_ts = ts

            if idx % stride != 0 and len(batch.frames) >= 1:
                continue
            if len(batch.frames) >= max_samples:
                continue

            rgb = frame.to_ndarray(format="rgb24")
            h, w = rgb.shape[:2]
            if w > max_width:
                scale = max_width / float(w)
                rgb = cv2.resize(rgb, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

            batch.frames.append(SampledFrame(frame_index=idx, timestamp_sec=round(ts, 3), rgb=rgb))

    return batch
