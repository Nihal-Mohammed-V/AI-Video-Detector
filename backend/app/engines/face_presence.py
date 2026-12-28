"""Stage 1 Face Presence & Tracking Baseline Engine (MediaPipe Tasks + OpenCV fallback)."""

import time
from pathlib import Path
from typing import Any
import urllib.request

import cv2
import mediapipe as mp

from app.config import BASE_DIR
from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.services.sampler import SampledFrame

_BLAZEFACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_MODEL_PATH = BASE_DIR / "models" / "blaze_face_short_range.tflite"


def _ensure_mediapipe_model() -> Path | None:
    """Return local BlazeFace TFLite path, attempting one-time download if absent."""
    if _MODEL_PATH.exists():
        return _MODEL_PATH
    try:
        _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_BLAZEFACE_URL, str(_MODEL_PATH))
        return _MODEL_PATH if _MODEL_PATH.exists() else None
    except Exception:
        return None


class FacePresenceEngine(DetectionEngine):
    """Counts faces and logs confidence/bounding boxes across sampled frames."""

    name = "face_presence_v1"
    version = "1.0.0"
    category = "face_manipulation"

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        frames: list[SampledFrame] = context.get("sampled_frames", [])

        if not frames:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="No frames available for face presence screening.",
                limitations=["No sampled frames provided."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        model_path = _ensure_mediapipe_model()
        detections_per_frame: list[dict[str, Any]] = []
        used_backend = "mediapipe_blazeface"

        if model_path is not None:
            options = mp.tasks.vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                min_detection_confidence=0.72,
            )
            with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
                for f in frames:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=f.rgb)
                    res = detector.detect(mp_image)
                    boxes = []
                    for det in res.detections:
                        score = float(det.categories[0].score) if det.categories else 0.0
                        bb = det.bounding_box
                        if bb.width < 24 or bb.height < 24:
                            continue
                        boxes.append(
                            {
                                "x": bb.origin_x,
                                "y": bb.origin_y,
                                "w": bb.width,
                                "h": bb.height,
                                "confidence": round(score, 3),
                            }
                        )
                    detections_per_frame.append(
                        {"frame_index": f.frame_index, "timestamp_sec": f.timestamp_sec, "faces": boxes}
                    )
        else:
            used_backend = "opencv_haar_fallback"
            haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
            cascade_path = Path(haar_dir) / "haarcascade_frontalface_default.xml" if haar_dir else None
            cascade = (
                cv2.CascadeClassifier(str(cascade_path))
                if cascade_path is not None and cascade_path.exists()
                else None
            )
            if cascade is None or cascade.empty():
                context["face_detections"] = []
                return EngineResult(
                    engine_name=self.name,
                    engine_version=self.version,
                    category=self.category,
                    status="inconclusive",
                    score=None,
                    summary="Face detector unavailable offline (BlazeFace TFLite missing and OpenCV Haar cascade not found).",
                    limitations=[
                        "Download blaze_face_short_range.tflite via scripts/download_models.py or install opencv-python-headless<5.",
                    ],
                    evidence=[],
                    execution_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
            for f in frames:
                gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
                rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                boxes = [
                    {"x": int(x), "y": int(y), "w": int(w), "h": int(h), "confidence": 0.6}
                    for (x, y, w, h) in rects
                ]
                detections_per_frame.append(
                    {"frame_index": f.frame_index, "timestamp_sec": f.timestamp_sec, "faces": boxes}
                )

        # Share detections in pipeline context for downstream Stage 2 face engines
        context["face_detections"] = detections_per_frame

        frames_with_faces = [d for d in detections_per_frame if d["faces"]]
        max_faces = max((len(d["faces"]) for d in detections_per_frame), default=0)
        avg_conf = 0.0
        if frames_with_faces:
            confs = [b["confidence"] for d in frames_with_faces for b in d["faces"]]
            avg_conf = float(sum(confs) / len(confs))

        evidence: list[EvidenceItem] = []
        if frames_with_faces:
            evidence.append(
                EvidenceItem(
                    category="face_manipulation",
                    start_sec=float(frames_with_faces[0]["timestamp_sec"]),
                    end_sec=float(frames_with_faces[-1]["timestamp_sec"]),
                    severity="info",
                    confidence=round(avg_conf, 3),
                    description=(
                        f"Detected faces in {len(frames_with_faces)}/{len(frames)} sampled frames "
                        f"(max {max_faces} face(s)/frame, mean detector confidence {avg_conf:.2f})."
                    ),
                    details={"backend": used_backend, "max_faces": max_faces, "frames_with_faces": len(frames_with_faces)},
                )
            )

        summary = (
            f"Faces detected in {len(frames_with_faces)}/{len(frames)} sampled frames (max {max_faces}/frame) via {used_backend}."
            if frames_with_faces
            else f"No clear frontal faces detected across {len(frames)} sampled frames ({used_backend})."
        )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(avg_conf, 3) if frames_with_faces else 0.0,
            summary=summary,
            limitations=[
                "Stage 1 checks face presence and detector confidence only; deepfake forgery scoring runs in Phase 3.",
                "Extreme profiles, heavy occlusion, or low resolution may yield zero detections.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
