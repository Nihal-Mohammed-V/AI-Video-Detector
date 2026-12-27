"""Stage 2 AI-Generated Video Detection Engine (Spectral/Temporal Heuristics + ONNX / Remote GPU)."""

import base64
import io
from pathlib import Path
import time
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

from app.config import BASE_DIR, settings
from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.engines.onnx_utils import run_batched_image_onnx
from app.services.sampler import SampledFrame

_DEFAULT_AI_GEN_ONNX = BASE_DIR / "models" / "ai_gen_classifier.onnx"


def _high_freq_anomaly_score(gray: np.ndarray) -> float:
    """Measure spectral high-frequency peakiness / checkerboard upsampling artifacts via 2D FFT."""
    img = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    img -= float(np.mean(img))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img))) + 1e-6
    log_mag = np.log1p(mag)

    cy, cx = 128, 128
    yy, xx = np.ogrid[:256, :256]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    outer = log_mag[dist >= 48]
    if outer.size == 0:
        return 0.0
    outer_mean = float(np.mean(outer))
    outer_std = float(np.std(outer)) + 1e-6
    peak_z = float((np.max(outer) - outer_mean) / outer_std)
    # Normalize peak_z (~3 is normal natural texture, >7 suggests periodic grid/upsampling peaks)
    return float(np.clip((peak_z - 4.0) / 6.0, 0.0, 1.0))


class AIGenDetectionEngine(DetectionEngine):
    """Detects synthetic/AI-generated video cues via spectral/temporal heuristics and optional ONNX."""

    name = "ai_gen_detector_v1"
    version = "1.0.0"
    category = "ai_generated"

    def __init__(self, model_path: Path | None = None, batch_size: int = 8) -> None:
        self.model_path = model_path or _DEFAULT_AI_GEN_ONNX
        self.batch_size = batch_size

    def _try_remote_gpu(self, frames: list[SampledFrame]) -> list[float] | None:
        if not settings.remote_gpu_worker_url:
            return None
        url = settings.remote_gpu_worker_url.rstrip("/") + "/infer/ai_generated"
        encoded: list[str] = []
        for f in frames:
            buf = io.BytesIO()
            Image.fromarray(f.rgb).save(buf, format="JPEG", quality=88)
            encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))

        headers = {}
        if settings.remote_gpu_api_key:
            headers["Authorization"] = f"Bearer {settings.remote_gpu_api_key}"

        try:
            with httpx.Client(timeout=25.0) as client:
                resp = client.post(url, json={"frames_b64": encoded}, headers=headers)
                if resp.status_code == 200:
                    scores = resp.json().get("scores")
                    if isinstance(scores, list) and len(scores) == len(frames):
                        return [float(s) for s in scores]
        except Exception:
            return None
        return None

    def _run_local_onnx(
        self, frames: list[SampledFrame], fake_index: int | None = None
    ) -> tuple[list[float], str]:
        cls_idx = settings.aigen_fake_class_index if fake_index is None else fake_index
        return run_batched_image_onnx(
            self.model_path,
            [f.rgb for f in frames],
            fake_index=cls_idx,
            batch_size=self.batch_size,
        )

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        frames: list[SampledFrame] = context.get("sampled_frames", [])
        mode: str = context.get("mode", "local")

        if not frames:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="No frames available for AI-generated video analysis.",
                limitations=["No sampled frames provided."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        # 1. Spectral high-frequency anomaly + temporal high-pass shimmer heuristic
        spectral_scores: list[float] = []
        prev_hp: np.ndarray | None = None
        temporal_shimmer: list[float] = []

        for f in frames:
            gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
            spectral_scores.append(_high_freq_anomaly_score(gray))

            blurred = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.0)
            hp = gray.astype(np.float32) - blurred
            if prev_hp is not None and hp.shape == prev_hp.shape:
                diff_std = float(np.std(hp - prev_hp))
                temporal_shimmer.append(diff_std)
            prev_hp = hp

        # 2. Optional ONNX classifier or remote GPU worker
        model_scores: list[float] | None = None
        source_label = "spectral_temporal_heuristic"

        if mode == "hybrid_gpu" and settings.remote_gpu_worker_url:
            remote_scores = self._try_remote_gpu(frames)
            if remote_scores is not None:
                model_scores = remote_scores
                source_label = f"remote_gpu:{settings.remote_gpu_worker_url}"

        if model_scores is None and self.model_path.exists():
            model_scores, source_label = self._run_local_onnx(frames)

        # Fuse per-frame scores
        fused_scores: list[float] = []
        for idx, spec in enumerate(spectral_scores):
            if model_scores is not None:
                fused_scores.append(0.75 * model_scores[idx] + 0.25 * spec)
            else:
                fused_scores.append(spec)

        mean_score = float(np.mean(fused_scores)) if fused_scores else 0.0
        max_score = float(np.max(fused_scores)) if fused_scores else 0.0

        evidence: list[EvidenceItem] = []
        # Group consecutive frames with fused score >= 0.55 into intervals
        start_idx: int | None = None
        for idx, sc in enumerate(fused_scores):
            if sc >= 0.55 and start_idx is None:
                start_idx = idx
            elif (sc < 0.55 or idx == len(fused_scores) - 1) and start_idx is not None:
                end_idx = idx if sc >= 0.55 else idx - 1
                seg_scores = fused_scores[start_idx : end_idx + 1]
                seg_mean = float(np.mean(seg_scores))
                evidence.append(
                    EvidenceItem(
                        category="ai_generated",
                        start_sec=frames[start_idx].timestamp_sec,
                        end_sec=frames[end_idx].timestamp_sec,
                        severity="high" if seg_mean >= 0.75 else "medium",
                        confidence=round(seg_mean, 3),
                        description=(
                            f"Synthetic-pattern cue ({source_label}) on {frames[start_idx].timestamp_sec:.2f}s–"
                            f"{frames[end_idx].timestamp_sec:.2f}s (mean score {seg_mean:.2f})."
                        ),
                        details={
                            "source": source_label,
                            "frame_count": len(seg_scores),
                            "mean_score": round(seg_mean, 4),
                            "mean_temporal_hp_std": round(float(np.mean(temporal_shimmer)), 3)
                            if temporal_shimmer
                            else None,
                        },
                    )
                )
                start_idx = None

        limitations = [
            "AI-generation detectors can degrade on unseen generators or heavy social-media recompression.",
            "Scores are uncalibrated raw signals and should be corroborated with provenance/tampering evidence.",
        ]
        if model_scores is None:
            limitations.insert(
                0,
                f"No ONNX synthetic-video weights found at {self.model_path.name}; using 2D FFT spectral & temporal heuristics only.",
            )

        summary = (
            f"Evaluated {len(frames)} sampled frames via {source_label} "
            f"(mean={mean_score:.2f}, max={max_score:.2f}). "
            + (
                f"Flagged {len(evidence)} suspicious interval(s)."
                if evidence
                else "No strong synthetic-generation intervals flagged."
            )
        )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(max_score, 3),
            summary=summary,
            limitations=limitations,
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
