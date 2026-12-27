"""Stage 2 Camcorder / Screen-Recording (CamRip) Detection Engine."""

import time
from typing import Any

import cv2
import numpy as np

from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.services.sampler import SampledFrame


def _moire_spike_score(gray: np.ndarray) -> float:
    """Detect isolated mid-band periodic grid peaks indicative of screen-pixel moire."""
    img = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    img -= float(np.mean(img))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(img))) + 1e-6
    log_mag = np.log1p(mag)

    cy, cx = 128, 128
    yy, xx = np.ogrid[:256, :256]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    mid_band = log_mag[(dist >= 18) & (dist <= 90)]
    if mid_band.size == 0:
        return 0.0
    mean_v = float(np.mean(mid_band))
    std_v = float(np.std(mid_band)) + 1e-6
    z = float((np.max(mid_band) - mean_v) / std_v)
    return float(np.clip((z - 4.5) / 5.5, 0.0, 1.0))


class CamRipEngine(DetectionEngine):
    """Detects screen-recording cues: moire aliasing, brightness flicker, and blackout frames."""

    name = "cam_recording_v1"
    version = "1.0.0"
    category = "cam_recording"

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
                summary="No frames available for cam-recording analysis.",
                limitations=["No sampled frames provided."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        moire_scores: list[float] = []
        mean_lumas: list[float] = []
        blackout_times: list[float] = []

        for f in frames:
            gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
            mean_l = float(np.mean(gray))
            std_l = float(np.std(gray))
            mean_lumas.append(mean_l)

            if mean_l < 6.0 and std_l < 3.0:
                blackout_times.append(f.timestamp_sec)
            else:
                moire_scores.append(_moire_spike_score(gray))

        # Check frame-to-frame luminance oscillation (flicker)
        flicker_score = 0.0
        if len(mean_lumas) >= 4:
            diffs = np.diff(np.asarray(mean_lumas, dtype=np.float32))
            sign_changes = int(np.sum(np.diff(np.signbit(diffs))))
            osc_ratio = sign_changes / max(1, len(diffs) - 1)
            amp = float(np.mean(np.abs(diffs)))
            if osc_ratio > 0.65 and amp > 4.0:
                flicker_score = float(np.clip((amp - 4.0) / 20.0, 0.2, 0.9))

        max_moire = max(moire_scores, default=0.0)
        evidence: list[EvidenceItem] = []

        if max_moire >= 0.55:
            evidence.append(
                EvidenceItem(
                    category="cam_recording",
                    start_sec=frames[0].timestamp_sec,
                    end_sec=frames[-1].timestamp_sec,
                    severity="medium" if max_moire >= 0.75 else "low",
                    confidence=round(max_moire, 3),
                    description=f"Periodic mid-band FFT grid peaks detected (max moire score {max_moire:.2f}; camSuspect).",
                    details={"max_moire_score": round(max_moire, 4)},
                )
            )

        if flicker_score > 0.0:
            evidence.append(
                EvidenceItem(
                    category="cam_recording",
                    start_sec=frames[0].timestamp_sec,
                    end_sec=frames[-1].timestamp_sec,
                    severity="low",
                    confidence=round(flicker_score, 3),
                    description=f"Alternating brightness flicker detected across sampled frames (score {flicker_score:.2f}).",
                    details={"flicker_score": round(flicker_score, 4)},
                )
            )

        if blackout_times:
            evidence.append(
                EvidenceItem(
                    category="cam_recording",
                    start_sec=blackout_times[0],
                    end_sec=blackout_times[-1],
                    severity="low",
                    confidence=0.6,
                    description=f"Detected {len(blackout_times)} near-black frame(s) at {', '.join(f'{t:.2f}s' for t in blackout_times[:5])}.",
                    details={"blackout_timestamps": blackout_times[:20]},
                )
            )

        overall = min(1.0, max(max_moire, flicker_score, 0.4 if blackout_times else 0.0))
        summary = (
            f"Screen-capture heuristics: max moire={max_moire:.2f}, flicker={flicker_score:.2f}, "
            f"blackout frames={len(blackout_times)}."
        )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(overall, 3),
            summary=summary,
            limitations=[
                "Moire and flicker are heuristic signals; patterned fabrics, blinds, or city lights can trigger false positives.",
                "High-quality tripod screen captures without aliasing may not trigger this detector.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
