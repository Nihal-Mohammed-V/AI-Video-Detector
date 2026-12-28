"""Stage 1 Video Tampering & Editing Anomaly Screening Engine."""

import time
from typing import Any

import cv2
import numpy as np

from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.services.sampler import SampledFrame


def _dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash for fast perceptual duplicate detection."""
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class TamperingScreeningEngine(DetectionEngine):
    """Detects abrupt scene cuts, duplicate frames, and PTS timestamp irregularities."""

    name = "tampering_screening_v1"
    version = "1.0.0"
    category = "tampering"

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        frames: list[SampledFrame] = context.get("sampled_frames", [])
        pts_anomalies: list[dict[str, Any]] = context.get("pts_anomalies", [])

        if len(frames) < 2:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="Insufficient sampled frames to evaluate temporal tampering.",
                limitations=["Fewer than 2 frames decoded."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        evidence: list[EvidenceItem] = []
        duplicate_count = 0
        scene_cut_count = 0

        prev_gray = cv2.cvtColor(frames[0].rgb, cv2.COLOR_RGB2GRAY)
        prev_hash = _dhash(prev_gray)
        prev_hist = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
        cv2.normalize(prev_hist, prev_hist)

        for cur in frames[1:]:
            gray = cv2.cvtColor(cur.rgb, cv2.COLOR_RGB2GRAY)
            cur_hash = _dhash(gray)
            cur_hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            cv2.normalize(cur_hist, cur_hist)

            ham_dist = _hamming(prev_hash, cur_hash)
            l1_diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
            hist_corr = float(cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_CORREL))

            # Duplicate / near-identical frame check
            if ham_dist <= 1 and l1_diff < 1.5:
                duplicate_count += 1
                evidence.append(
                    EvidenceItem(
                        category="tampering",
                        start_sec=cur.timestamp_sec,
                        end_sec=cur.timestamp_sec,
                        severity="low",
                        confidence=0.65,
                        description=f"Near-identical consecutive sampled frame at {cur.timestamp_sec:.2f}s (dHash dist={ham_dist}, L1={l1_diff:.2f}).",
                        details={"frame_index": cur.frame_index, "hamming_distance": ham_dist, "l1_diff": round(l1_diff, 3)},
                    )
                )

            # Abrupt scene-cut / splice check
            if hist_corr < 0.55 and l1_diff > 35.0:
                scene_cut_count += 1
                evidence.append(
                    EvidenceItem(
                        category="tampering",
                        start_sec=cur.timestamp_sec,
                        end_sec=cur.timestamp_sec,
                        severity="medium" if hist_corr < 0.3 else "low",
                        confidence=round(min(0.95, max(0.3, 1.0 - hist_corr)), 3),
                        description=f"Abrupt scene transition at {cur.timestamp_sec:.2f}s (hist_corr={hist_corr:.2f}, L1={l1_diff:.1f}).",
                        details={"frame_index": cur.frame_index, "hist_corr": round(hist_corr, 3), "l1_diff": round(l1_diff, 2)},
                    )
                )

            prev_gray = gray
            prev_hash = cur_hash
            prev_hist = cur_hist

        for anomaly in pts_anomalies[:10]:
            evidence.append(
                EvidenceItem(
                    category="tampering",
                    start_sec=float(anomaly["timestamp_sec"]),
                    end_sec=float(anomaly["timestamp_sec"]),
                    severity="medium",
                    confidence=0.75,
                    description=f"Container timestamp irregularity ({anomaly['type']}, delta={anomaly['delta_sec']}s).",
                    details=anomaly,
                )
            )

        total_transitions = len(frames) - 1
        duplicate_ratio = duplicate_count / max(1, total_transitions)
        mostly_static = duplicate_ratio >= 0.85 and scene_cut_count == 0 and not pts_anomalies

        if mostly_static:
            # A static/unchanging clip (slide, title card, idle camera) is not evidence of tampering.
            evidence = [
                EvidenceItem(
                    category="tampering",
                    start_sec=frames[0].timestamp_sec,
                    end_sec=frames[-1].timestamp_sec,
                    severity="info",
                    confidence=round(duplicate_ratio, 3),
                    description=(
                        f"Video appears mostly static/unchanging ({duplicate_count}/{total_transitions} consecutive "
                        "sampled frame transitions are near-identical). Not scored as tampering."
                    ),
                    details={
                        "duplicate_count": duplicate_count,
                        "total_transitions": total_transitions,
                        "duplicate_ratio": round(duplicate_ratio, 3),
                        "mostly_static": True,
                    },
                )
            ]
            raw_score = 0.0
            summary = (
                f"Mostly static clip ({duplicate_count}/{total_transitions} near-identical transitions), "
                f"0 abrupt scene cuts, and 0 PTS irregularities. No tampering signal."
            )
        else:
            dup_component = min(0.35, duplicate_count * 0.1)
            raw_score = min(1.0, (scene_cut_count * 0.25) + dup_component + (len(pts_anomalies) * 0.25))
            summary = (
                f"Detected {scene_cut_count} abrupt scene cut(s), {duplicate_count} duplicate sampled frame(s), "
                f"and {len(pts_anomalies)} PTS irregularity(ies)."
            )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(raw_score, 3),
            summary=summary,
            limitations=[
                "Stage 1 uses sparse frame sampling; brief single-frame splices between sampled timestamps may be missed.",
                "Scene cuts are normal in edited videos and do not alone prove malicious tampering.",
                "Uniformly static clips (slides, still shots, idle feeds) are treated as informational rather than tampering.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
