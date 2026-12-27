"""IOU-based face tracking and face-crop utilities across sampled frames."""

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class FaceSample:
    """Single face detection linked to a frame and timestamp."""

    frame_index: int
    timestamp_sec: float
    bbox: dict[str, int]  # x, y, w, h
    confidence: float


@dataclass
class FaceTrack:
    """A tracked face across consecutive sampled frames."""

    track_id: int
    samples: list[FaceSample] = field(default_factory=list)

    @property
    def last_bbox(self) -> dict[str, int]:
        return self.samples[-1].bbox


def _bbox_iou(a: dict[str, int], b: dict[str, int]) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["w"], ay1 + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["w"], by1 + b["h"]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (a["w"] * a["h"]) + (b["w"] * b["h"]) - inter
    return float(inter / union) if union > 0 else 0.0


def build_face_tracks(
    detections_per_frame: list[dict[str, Any]],
    iou_threshold: float = 0.25,
) -> list[FaceTrack]:
    """Group per-frame face detections into tracks using greedy IOU matching."""
    tracks: list[FaceTrack] = []
    next_id = 1

    for entry in detections_per_frame:
        frame_idx = int(entry["frame_index"])
        ts = float(entry["timestamp_sec"])
        faces = entry.get("faces", [])

        used_tracks: set[int] = set()
        for det in faces:
            bbox = {
                "x": int(det["x"]),
                "y": int(det["y"]),
                "w": max(1, int(det["w"])),
                "h": max(1, int(det["h"])),
            }
            conf = float(det.get("confidence", 0.0))

            best_track: FaceTrack | None = None
            best_iou = iou_threshold
            for tr in tracks:
                if tr.track_id in used_tracks:
                    continue
                iou = _bbox_iou(tr.last_bbox, bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_track = tr

            sample = FaceSample(
                frame_index=frame_idx,
                timestamp_sec=ts,
                bbox=bbox,
                confidence=conf,
            )
            if best_track is not None:
                best_track.samples.append(sample)
                used_tracks.add(best_track.track_id)
            else:
                tracks.append(FaceTrack(track_id=next_id, samples=[sample]))
                used_tracks.add(next_id)
                next_id += 1

    return tracks


def crop_face(
    rgb: np.ndarray,
    bbox: dict[str, int],
    expand: float = 1.25,
    target_size: int = 224,
) -> np.ndarray:
    """Crop a face region with margin expansion and resize to target_size x target_size."""
    h, w = rgb.shape[:2]
    cx = bbox["x"] + bbox["w"] / 2.0
    cy = bbox["y"] + bbox["h"] / 2.0
    side = max(bbox["w"], bbox["h"]) * expand

    x1 = max(0, int(round(cx - side / 2.0)))
    y1 = max(0, int(round(cy - side / 2.0)))
    x2 = min(w, int(round(cx + side / 2.0)))
    y2 = min(h, int(round(cy + side / 2.0)))

    if x2 <= x1 or y2 <= y1:
        return cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)

    crop = rgb[y1:y2, x1:x2]
    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
