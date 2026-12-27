"""Stage 2 Audio-Visual Consistency & Stream Sync Engine."""

import time
from typing import Any

import av
import numpy as np

from app.engines.base import DetectionEngine, EngineResult, EvidenceItem


class AudioVisualEngine(DetectionEngine):
    """Checks audio-video stream duration alignment and basic speech-activity consistency."""

    name = "audio_visual_sync_v1"
    version = "1.0.0"
    category = "audio_visual"

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()

        try:
            with av.open(str(video_path)) as container:
                video_stream = next((s for s in container.streams if s.type == "video"), None)
                audio_stream = next((s for s in container.streams if s.type == "audio"), None)

                if audio_stream is None:
                    return EngineResult(
                        engine_name=self.name,
                        engine_version=self.version,
                        category=self.category,
                        status="skipped",
                        score=None,
                        summary="No audio stream present in video; audio-visual sync check skipped.",
                        limitations=["Video contains no audio track."],
                        evidence=[],
                        execution_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )

                v_dur = (
                    float(video_stream.duration * video_stream.time_base)
                    if video_stream and video_stream.duration and video_stream.time_base
                    else None
                )
                a_dur = (
                    float(audio_stream.duration * audio_stream.time_base)
                    if audio_stream.duration and audio_stream.time_base
                    else None
                )

                rms_values: list[float] = []
                for idx, frame in enumerate(container.decode(audio=0)):
                    if idx >= 150:
                        break
                    arr = frame.to_ndarray().astype(np.float32)
                    if arr.size > 0:
                        rms_values.append(float(np.sqrt(np.mean(arr ** 2))))
        except Exception as exc:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary=f"Audio decoding failed: {exc}",
                limitations=["Could not decode audio stream cleanly."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        evidence: list[EvidenceItem] = []
        score = 0.0

        if v_dur is not None and a_dur is not None:
            drift = abs(v_dur - a_dur)
            if drift > 0.75:
                score = min(1.0, drift / 3.0)
                evidence.append(
                    EvidenceItem(
                        category="audio_visual",
                        start_sec=0.0,
                        end_sec=round(max(v_dur, a_dur), 2),
                        severity="medium" if drift > 2.0 else "low",
                        confidence=round(min(0.9, 0.4 + drift * 0.15), 3),
                        description=f"Audio/video stream duration mismatch of {drift:.2f}s (video={v_dur:.2f}s, audio={a_dur:.2f}s).",
                        details={"video_duration_sec": round(v_dur, 3), "audio_duration_sec": round(a_dur, 3), "drift_sec": round(drift, 3)},
                    )
                )

        mean_rms = float(np.mean(rms_values)) if rms_values else 0.0
        summary = (
            f"Audio track analyzed (mean RMS={mean_rms:.4f}). "
            + (f"Flagged {len(evidence)} stream-sync cue(s)." if evidence else "No stream-duration mismatch detected.")
        )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(score, 3),
            summary=summary,
            limitations=[
                "Checks container stream duration alignment and RMS energy; phoneme-level lip-sync (SyncNet) is not bundled.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
