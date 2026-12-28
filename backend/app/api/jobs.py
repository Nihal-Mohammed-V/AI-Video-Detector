"""Analysis job endpoints and WebSocket progress stream."""

from datetime import datetime, timezone
import hmac
import html
import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.responses import HTMLResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal, get_db
from app.models import AnalysisJob, Video
from app.schemas import JobCreateRequest, JobOut
from app.services.worker import job_manager

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


def _validate_uuid(val: str) -> str:
    try:
        return str(uuid.UUID(val))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid UUID identifier.") from exc


@router.post("", response_model=JobOut, status_code=status.HTTP_201_CREATED)
def create_job(payload: JobCreateRequest, db: Session = Depends(get_db)) -> JobOut:
    """Create and enqueue a new analysis job for an existing video."""
    if payload.mode not in ("local", "hybrid_gpu"):
        raise HTTPException(status_code=400, detail="mode must be 'local' or 'hybrid_gpu'.")

    video_id = _validate_uuid(payload.video_id)
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    job = AnalysisJob(video_id=video.id, mode=payload.mode, status="queued", stage="queued", progress=0.0)
    db.add(job)
    db.commit()
    db.refresh(job)

    job_manager.enqueue(job.id)
    return JobOut.model_validate(job)


@router.get("/video/{video_id}", response_model=list[JobOut])
def list_jobs_for_video(video_id: str, db: Session = Depends(get_db)) -> list[JobOut]:
    """List analysis jobs for a given video."""
    video_id = _validate_uuid(video_id)
    rows = db.scalars(
        select(AnalysisJob).where(AnalysisJob.video_id == video_id).order_by(AnalysisJob.created_at.desc())
    ).all()
    return [JobOut.model_validate(j) for j in rows]


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: str, db: Session = Depends(get_db)) -> JobOut:
    """Get current status and results for an analysis job."""
    job_id = _validate_uuid(job_id)
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JobOut.model_validate(job)


@router.post("/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str, db: Session = Depends(get_db)) -> JobOut:
    """Request cancellation of a queued or running job."""
    job_id = _validate_uuid(job_id)
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status in ("completed", "failed", "cancelled"):
        return JobOut.model_validate(job)

    job_manager.cancel(job_id)
    job.status = "cancelled"
    job.stage = "cancelled"
    job.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(job)
    job_manager.broadcast_cancelled(job)
    return JobOut.model_validate(job)


@router.get("/{job_id}/export/json")
def export_job_json(job_id: str, db: Session = Depends(get_db)) -> Response:
    """Download the complete forensic report as a JSON file."""
    job_id = _validate_uuid(job_id)
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    report = job.final_result or job.preliminary_result
    if report is None:
        raise HTTPException(status_code=400, detail="No analysis report available yet for this job.")

    payload = json.dumps({"job_id": job.id, "video_id": job.video_id, "report": report}, indent=2)
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="verityai-report-{job_id}.json"'},
    )


@router.get("/{job_id}/export/html", response_class=HTMLResponse)
def export_job_html(job_id: str, db: Session = Depends(get_db)) -> HTMLResponse:
    """Render a self-contained printable forensic report (saveable as PDF via browser print)."""
    job_id = _validate_uuid(job_id)
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    report = job.final_result or job.preliminary_result
    if report is None:
        raise HTTPException(status_code=400, detail="No analysis report available yet for this job.")

    meta = report.get("metadata_summary", {})
    engines = report.get("engines", [])
    rows_html = []
    for eng in engines:
        ev_items = "".join(
            f"<li><code>[{ev['start_sec']:.2f}s–{ev['end_sec']:.2f}s]</code> "
            f"<strong>{html.escape(ev['severity'].upper())}</strong>: {html.escape(ev['description'])}</li>"
            for ev in eng.get("evidence", [])
        )
        rows_html.append(
            f"<section style='margin-bottom:16px;padding:12px;border:1px solid #cbd5e1;border-radius:8px;'>"
            f"<h3 style='margin:0 0 6px 0;'>{html.escape(eng['engine_name'])} "
            f"<small style='color:#64748b;'>({html.escape(eng['category'])})</small></h3>"
            f"<p style='margin:4px 0;'>{html.escape(eng['summary'])}</p>"
            f"<ul>{ev_items or '<li>No specific anomalies flagged.</li>'}</ul>"
            f"</section>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>VerityAI Forensic Report - {html.escape(job_id)}</title></head>
<body style="font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;color:#0f172a;line-height:1.5;">
  <h1>VerityAI Forensic Investigation Report</h1>
  <p><strong>Job ID:</strong> <code>{html.escape(job_id)}</code> | <strong>SHA-256:</strong> <code>{html.escape(str(meta.get('sha256', '')))}</code></p>
  <p><strong>Resolution:</strong> {html.escape(str(meta.get('resolution')))} | <strong>FPS:</strong> {html.escape(str(meta.get('fps')))} | <strong>Duration:</strong> {html.escape(str(meta.get('duration_seconds')))}s</p>
  <div style="background:#f1f5f9;padding:12px;border-radius:8px;margin:16px 0;">
    <strong>Overall Assessment:</strong> {html.escape(str(report.get('overall_assessment', '')))}
  </div>
  {''.join(rows_html)}
  <script>window.onload = function() {{ /* Ready for Print/Save as PDF */ }};</script>
</body>
</html>"""
    return HTMLResponse(content=doc)


def _ws_is_authorized(websocket: WebSocket) -> bool:
    if not settings.api_key:
        return True
    token = websocket.query_params.get("api_key") or websocket.headers.get("x-api-key")
    if not token:
        auth = websocket.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    return bool(token) and hmac.compare_digest(token, settings.api_key)


@router.websocket("/{job_id}/ws")
async def job_progress_ws(websocket: WebSocket, job_id: str) -> None:
    """Stream real-time progress updates for a job."""
    if not _ws_is_authorized(websocket):
        await websocket.close(code=4401, reason="Invalid or missing API key.")
        return
    await websocket.accept()
    job_manager.register_ws(job_id, websocket)
    try:
        with SessionLocal() as db:
            job = db.get(AnalysisJob, job_id)
            if job is not None:
                await websocket.send_json(
                    {
                        "job_id": job.id,
                        "status": job.status,
                        "stage": job.stage,
                        "progress": job.progress,
                        "preliminary_result": job.preliminary_result,
                        "final_result": job.final_result,
                        "error_message": job.error_message,
                    }
                )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        job_manager.unregister_ws(job_id, websocket)
