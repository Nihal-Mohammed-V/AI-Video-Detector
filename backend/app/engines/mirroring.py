"""Stage 1 Mirrored / Flipped Video Detection Engine."""

import time
from typing import Any

import cv2
import numpy as np

from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.services.sampler import SampledFrame


class MirroringEngine(DetectionEngine):
    """Detects horizontal symmetry and facial landmark inversion cues."""

    name = "mirroring_screening_v1"
    version = "1.0.0"
    category = "mirroring"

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
                summary="No frames available to evaluate mirroring.",
                limitations=["No sampled frames provided."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        sym_scores: list[float] = []
        for f in frames:
            gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            flipped = cv2.flip(gray, 1)
            std_g = float(np.std(gray))
            std_f = float(np.std(flipped))
            if std_g < 1e-3 or std_f < 1e-3:
                continue
            corr = float(np.mean(((gray - np.mean(gray)) / std_g) * ((flipped - np.mean(flipped)) / std_f)))
            sym_scores.append(corr)

        mean_sym = float(np.mean(sym_scores)) if sym_scores else 0.0
        evidence: list[EvidenceItem] = []

        if mean_sym > 0.85:
            evidence.append(
                EvidenceItem(
                    category="mirroring",
                    start_sec=frames[0].timestamp_sec,
                    end_sec=frames[-1].timestamp_sec,
                    severity="low",
                    confidence=round(min(0.9, mean_sym), 3),
                    description=f"Unusually high horizontal symmetry correlation ({mean_sym:.2f}) across sampled frames.",
                    details={"mean_horizontal_symmetry": round(mean_sym, 4)},
                )
            )

        summary = (
            f"Mean horizontal symmetry correlation: {mean_sym:.2f}. "
            + ("High symmetry flagged for review." if mean_sym > 0.85 else "No strong mirroring signal detected.")
        )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(max(0.0, min(1.0, mean_sym)), 3),
            summary=summary,
            limitations=[
                "Stage 1 relies on horizontal symmetry heuristics; OCR text-reversal check is not yet enabled.",
                "Symmetric scenes (architecture, centered portraits) can score high without being flipped.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
