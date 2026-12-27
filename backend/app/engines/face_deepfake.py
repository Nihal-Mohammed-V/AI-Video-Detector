"""Stage 2 Face Manipulation (Deepfake) Detection Engine via ONNX Runtime or Remote GPU Hook."""

import base64
import io
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image

from app.config import BASE_DIR, settings
from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.engines.onnx_utils import get_cached_session as _get_cached_session, run_batched_image_onnx
from app.services.face_tracker import FaceTrack, build_face_tracks, crop_face
from app.services.sampler import SampledFrame

_DEFAULT_ONNX_PATH = BASE_DIR / "models" / "face_deepfake.onnx"


class FaceDeepfakeEngine(DetectionEngine):
    """Runs batched ONNX face-forgery classification (or remote GPU offload) per face track."""

    name = "face_deepfake_onnx_v1"
    version = "1.0.0"
    category = "face_manipulation"

    def __init__(self, model_path: Path | None = None, batch_size: int = 8) -> None:
        self.model_path = model_path or _DEFAULT_ONNX_PATH
        self.batch_size = batch_size

    def _try_remote_gpu(self, crops: list[np.ndarray]) -> list[float] | None:
        """Optional Mode B: offload face-crop batch to configured remote/Colab GPU worker."""
        if not settings.remote_gpu_worker_url:
            return None
        url = settings.remote_gpu_worker_url.rstrip("/") + "/infer/face_deepfake"
        encoded_crops: list[str] = []
        for crop in crops:
            buf = io.BytesIO()
            Image.fromarray(crop).save(buf, format="JPEG", quality=90)
            encoded_crops.append(base64.b64encode(buf.getvalue()).decode("ascii"))

        headers = {}
        if settings.remote_gpu_api_key:
            headers["Authorization"] = f"Bearer {settings.remote_gpu_api_key}"

        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(url, json={"crops_b64": encoded_crops}, headers=headers)
                if resp.status_code == 200:
                    scores = resp.json().get("scores")
                    if isinstance(scores, list) and len(scores) == len(crops):
                        return [float(s) for s in scores]
        except Exception:
            return None
        return None

    def _run_local_onnx(self, crops: list[np.ndarray]) -> tuple[list[float], str]:
        """Run batched CPU ONNX Runtime inference on cropped faces."""
        return run_batched_image_onnx(
            self.model_path,
            crops,
            fake_index=settings.deepfake_fake_class_index,
            batch_size=self.batch_size,
        )

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        frames: list[SampledFrame] = context.get("sampled_frames", [])
        detections_per_frame: list[dict[str, Any]] = context.get("face_detections", [])
        mode: str = context.get("mode", "local")

        if not detections_per_frame or all(not d.get("faces") for d in detections_per_frame):
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="skipped",
                score=None,
                summary="No clear faces detected in Stage 1; deepfake analysis skipped.",
                limitations=["Face manipulation analysis requires at least one detected face track."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        all_tracks: list[FaceTrack] = build_face_tracks(detections_per_frame)
        min_samples = 2 if len(frames) >= 4 else 1
        tracks = [tr for tr in all_tracks if len(tr.samples) >= min_samples]
        if not tracks:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="skipped",
                score=None,
                summary="No persistent face tracks detected (transient single-frame detections ignored).",
                limitations=["Requires a face to persist across at least 2 sampled frames."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        frame_map = {f.frame_index: f for f in frames}

        # Collect face crops paired with their track/sample index
        crops: list[np.ndarray] = []
        crop_refs: list[tuple[FaceTrack, int]] = []
        for tr in tracks:
            for s_idx, sample in enumerate(tr.samples):
                sf = frame_map.get(sample.frame_index)
                if sf is None:
                    continue
                crops.append(crop_face(sf.rgb, sample.bbox, expand=1.25, target_size=224))
                crop_refs.append((tr, s_idx))

        if not crops:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="Face detections could not be aligned to decoded frames.",
                limitations=["No matching sampled frames for detected face bounding boxes."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        scores: list[float] | None = None
        inference_source = "unavailable"

        if mode == "hybrid_gpu" and settings.remote_gpu_worker_url:
            remote_scores = self._try_remote_gpu(crops)
            if remote_scores is not None:
                scores = remote_scores
                inference_source = f"remote_gpu:{settings.remote_gpu_worker_url}"

        if scores is None and self.model_path.exists():
            scores, inference_source = self._run_local_onnx(crops)

        if scores is None:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary=(
                    f"Tracked {len(tracks)} face(s) ({len(crops)} crops ready), but no ONNX face-forgery "
                    f"weights are installed at {self.model_path.name}."
                ),
                limitations=[
                    f"Place an exported FaceForensics++/DeepfakeBench ONNX model at {self.model_path} or configure VERITY_REMOTE_GPU_WORKER_URL.",
                ],
                evidence=[
                    EvidenceItem(
                        category="face_manipulation",
                        start_sec=tr.samples[0].timestamp_sec,
                        end_sec=tr.samples[-1].timestamp_sec,
                        severity="info",
                        confidence=round(sum(s.confidence for s in tr.samples) / len(tr.samples), 3),
                        description=f"Face Track #{tr.track_id} ({len(tr.samples)} sampled frames) awaiting ONNX weights.",
                        details={"track_id": tr.track_id, "samples": len(tr.samples)},
                    )
                    for tr in tracks
                ],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        # Aggregate per-track scores
        track_scores: dict[int, list[float]] = {tr.track_id: [] for tr in tracks}
        for (tr, _), sc in zip(crop_refs, scores):
            track_scores[tr.track_id].append(sc)

        evidence: list[EvidenceItem] = []
        max_track_score = 0.0
        for tr in tracks:
            sc_list = track_scores.get(tr.track_id, [])
            if not sc_list:
                continue
            mean_sc = float(sum(sc_list) / len(sc_list))
            max_track_score = max(max_track_score, mean_sc)
            severity = "high" if mean_sc >= 0.75 else "medium" if mean_sc >= 0.5 else "info"
            evidence.append(
                EvidenceItem(
                    category="face_manipulation",
                    start_sec=tr.samples[0].timestamp_sec,
                    end_sec=tr.samples[-1].timestamp_sec,
                    severity=severity,
                    confidence=round(mean_sc, 3),
                    description=(
                        f"Face Track #{tr.track_id} ({len(sc_list)} crops): mean manipulation score {mean_sc:.2f} "
                        f"via {inference_source}."
                    ),
                    details={
                        "track_id": tr.track_id,
                        "mean_score": round(mean_sc, 4),
                        "max_score": round(max(sc_list), 4),
                        "inference_source": inference_source,
                    },
                )
            )

        summary = (
            f"Analyzed {len(tracks)} face track(s) ({len(crops)} crops) via {inference_source}. "
            + (
                f"Suspicious manipulation signal detected (max track score {max_track_score:.2f})."
                if max_track_score >= 0.5
                else f"No strong face manipulation signal detected (max track score {max_track_score:.2f})."
            )
        )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(max_track_score, 3),
            summary=summary,
            limitations=[
                "Scores are raw uncalibrated model outputs; inspect highlighted face tracks directly.",
                "Heavy compression, extreme head pose, or makeup can degrade classifier accuracy.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
