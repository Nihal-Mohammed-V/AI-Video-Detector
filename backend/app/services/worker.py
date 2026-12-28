"""Lightweight background job runner and WebSocket progress broadcaster."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import threading
import time
from typing import Any

from fastapi import WebSocket

from app.config import settings
from app.db import SessionLocal
from app.engines import (
    AIGenDetectionEngine,
    AudioVisualEngine,
    CamRipEngine,
    DetectionEngine,
    EngineResult,
    FaceDeepfakeEngine,
    FacePresenceEngine,
    MirroringEngine,
    ProvenanceEngine,
    TamperingScreeningEngine,
)
from app.models import AnalysisJob, Video
from app.services.aggregator import build_aggregated_report
from app.services.sampler import sample_video_frames


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _build_report(
    *,
    phase: str,
    mode: str,
    video_snapshot: dict[str, Any],
    sampled_count: int,
    total_decoded: int,
    results: list[EngineResult],
    stage_label: str,
) -> dict[str, Any]:
    return build_aggregated_report(
        phase=phase,
        mode=mode,
        remote_gpu_configured=bool(settings.remote_gpu_worker_url),
        video_snapshot=video_snapshot,
        sampled_count=sampled_count,
        total_decoded=total_decoded,
        results=results,
        stage_label=stage_label,
    )


class JobManager:
    """Manages background analysis jobs, cancellation flags, and WebSocket subscribers."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=settings.max_workers, thread_name_prefix="verity-worker")
        self._cancel_flags: dict[str, threading.Event] = {}
        self._subscribers: dict[str, set[WebSocket]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def register_ws(self, job_id: str, ws: WebSocket) -> None:
        self._subscribers.setdefault(job_id, set()).add(ws)

    def unregister_ws(self, job_id: str, ws: WebSocket) -> None:
        if job_id in self._subscribers:
            self._subscribers[job_id].discard(ws)
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def _broadcast(self, job_id: str, payload: dict[str, Any]) -> None:
        if self._loop is None or job_id not in self._subscribers:
            return
        sockets = list(self._subscribers.get(job_id, set()))
        for ws in sockets:
            asyncio.run_coroutine_threadsafe(self._safe_send(ws, payload), self._loop)

    @staticmethod
    async def _safe_send(ws: WebSocket, payload: dict[str, Any]) -> None:
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    def enqueue(self, job_id: str) -> None:
        cancel_event = threading.Event()
        self._cancel_flags[job_id] = cancel_event
        self._executor.submit(self._run_job, job_id, cancel_event)

    def cancel(self, job_id: str) -> bool:
        event = self._cancel_flags.get(job_id)
        if event is not None:
            event.set()
            return True
        return False

    def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        error_message: str | None = None,
        preliminary_result: dict[str, Any] | None = None,
        final_result: dict[str, Any] | None = None,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Persist job updates safely. Returns False if update was skipped because job is cancelled."""
        with SessionLocal() as db:
            job = db.get(AnalysisJob, job_id)
            if job is None:
                return False
            is_cancelled = job.status == "cancelled" or (cancel_event is not None and cancel_event.is_set())
            if is_cancelled and status != "cancelled":
                if job.status != "cancelled":
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    job.completed_at = job.completed_at or _utcnow()
                    db.commit()
                    db.refresh(job)
                    self._broadcast_job(job)
                return False
            if status is not None:
                job.status = status
            if stage is not None:
                job.stage = stage
            if progress is not None:
                job.progress = progress
            if error_message is not None:
                job.error_message = error_message
            if preliminary_result is not None:
                job.preliminary_result = preliminary_result
            if final_result is not None:
                job.final_result = final_result
            if started_at is not None:
                job.started_at = started_at
            if completed_at is not None:
                job.completed_at = completed_at
            db.commit()
            db.refresh(job)
            self._broadcast_job(job)
            return True

    def _broadcast_job(self, job: AnalysisJob) -> None:
        self._broadcast(
            job.id,
            {
                "job_id": job.id,
                "status": job.status,
                "stage": job.stage,
                "progress": job.progress,
                "preliminary_result": job.preliminary_result,
                "final_result": job.final_result,
                "error_message": job.error_message,
            },
        )

    def broadcast_cancelled(self, job: AnalysisJob) -> None:
        """Notify WebSocket listeners that a job was cancelled via the API."""
        self._broadcast_job(job)

    def _mark_cancelled(self, job_id: str) -> None:
        self._update_job(job_id, status="cancelled", stage="cancelled", completed_at=_utcnow())

    def _run_job(self, job_id: str, cancel_event: threading.Event) -> None:
        try:
            with SessionLocal() as db:
                job = db.get(AnalysisJob, job_id)
                if job is None:
                    return
                if job.status == "cancelled":
                    cancel_event.set()
                    return
                video = db.get(Video, job.video_id)
                if video is None:
                    self._update_job(
                        job_id,
                        status="failed",
                        stage="error",
                        error_message="Associated video record not found.",
                        completed_at=_utcnow(),
                        cancel_event=cancel_event,
                    )
                    return

                video_path = video.stored_path
                video_snapshot = {
                    "id": video.id,
                    "filename": video.original_filename,
                    "sha256": video.sha256_hash,
                    "duration_seconds": video.duration_seconds,
                    "fps": video.fps,
                    "width": video.width,
                    "height": video.height,
                    "video_codec": video.video_codec,
                    "audio_codec": video.audio_codec,
                    "container_format": video.container_format,
                    "thumbnails": video.thumbnails,
                    "raw_metadata": video.raw_metadata,
                }
                mode = job.mode

            if cancel_event.is_set():
                self._mark_cancelled(job_id)
                return

            if not self._update_job(
                job_id,
                status="running",
                stage="stage1_sampling",
                progress=0.15,
                started_at=_utcnow(),
                cancel_event=cancel_event,
            ):
                return

            sample_batch = sample_video_frames(video_path, max_samples=96, max_width=640)
            context: dict[str, Any] = {
                "sampled_frames": sample_batch.frames,
                "total_decoded_frames": sample_batch.total_decoded_frames,
                "pts_anomalies": sample_batch.pts_anomalies,
                "video_metadata": video_snapshot,
                "raw_metadata": video_snapshot.get("raw_metadata", {}),
                "mode": mode,
            }

            stage1_engines: list[DetectionEngine] = [
                TamperingScreeningEngine(),
                MirroringEngine(),
                FacePresenceEngine(),
            ]

            engine_results: list[EngineResult] = []
            for idx, engine in enumerate(stage1_engines):
                if cancel_event.is_set():
                    self._mark_cancelled(job_id)
                    return
                if not self._update_job(
                    job_id,
                    stage=f"stage1_{engine.category}",
                    progress=round(0.25 + (0.35 * (idx / len(stage1_engines))), 2),
                    cancel_event=cancel_event,
                ):
                    return
                engine_results.append(engine.analyze(video_path, context))

            if cancel_event.is_set():
                self._mark_cancelled(job_id)
                return

            preliminary = _build_report(
                phase="phase3_stage1_preliminary",
                mode=mode,
                video_snapshot=video_snapshot,
                sampled_count=len(sample_batch.frames),
                total_decoded=sample_batch.total_decoded_frames,
                results=engine_results,
                stage_label="Stage 1 screening",
            )
            if not self._update_job(
                job_id,
                stage="stage2_face_deepfake",
                progress=0.65,
                preliminary_result=preliminary,
                cancel_event=cancel_event,
            ):
                return

            # Stage 2: Bounded Parallel Deep Analysis (respects 8 GB RAM baseline)
            t_job_start = time.monotonic()
            stage2_engines: list[DetectionEngine] = [
                FaceDeepfakeEngine(),
                AIGenDetectionEngine(),
                CamRipEngine(),
                AudioVisualEngine(),
                ProvenanceEngine(),
            ]
            if not self._update_job(
                job_id,
                stage="stage2_parallel_analysis",
                progress=0.72,
                cancel_event=cancel_event,
            ):
                return

            # Do NOT use `with ThreadPoolExecutor(...)` because __exit__ calls
            # shutdown(wait=True), which blocks indefinitely on timed-out engines.
            s2_pool = ThreadPoolExecutor(
                max_workers=settings.stage2_concurrency, thread_name_prefix="verity-s2"
            )
            ordered_results: dict[str, EngineResult] = {}
            try:
                futures = {
                    s2_pool.submit(eng.analyze, video_path, dict(context)): eng
                    for eng in stage2_engines
                }
                pending = set(futures.keys())
                from concurrent.futures import FIRST_COMPLETED, wait as futures_wait

                while pending:
                    if cancel_event.is_set():
                        self._mark_cancelled(job_id)
                        return
                    remaining = settings.job_timeout_seconds - (time.monotonic() - t_job_start)
                    if remaining <= 0:
                        raise TimeoutError(f"Analysis exceeded job timeout of {settings.job_timeout_seconds}s.")
                    done, pending = futures_wait(
                        pending,
                        timeout=min(0.25, remaining),
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        eng = futures[fut]
                        ordered_results[eng.name] = fut.result()
            finally:
                s2_pool.shutdown(wait=False, cancel_futures=True)

            if cancel_event.is_set():
                self._mark_cancelled(job_id)
                return

            for eng in stage2_engines:
                engine_results.append(ordered_results[eng.name])

            final_report = _build_report(
                phase="phase7_production_pipeline",
                mode=mode,
                video_snapshot=video_snapshot,
                sampled_count=len(sample_batch.frames),
                total_decoded=sample_batch.total_decoded_frames,
                results=engine_results,
                stage_label="Stage 1 + Stage 2 analysis",
            )

            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=1.0,
                final_result=final_report,
                completed_at=_utcnow(),
                cancel_event=cancel_event,
            )
        except Exception as exc:
            if cancel_event.is_set():
                self._mark_cancelled(job_id)
            else:
                self._update_job(
                    job_id,
                    status="failed",
                    stage="error",
                    error_message=str(exc),
                    completed_at=_utcnow(),
                    cancel_event=cancel_event,
                )
        finally:
            self._cancel_flags.pop(job_id, None)


job_manager = JobManager()
