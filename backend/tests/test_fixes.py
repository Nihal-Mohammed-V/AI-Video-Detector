"""Regression tests covering reported bugs, gaps, auth, rate limiting, and DB isolation."""

from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from app.config import BASE_DIR, settings
from app.db import SessionLocal
from app.engines.base import EngineResult
from app.engines.face_presence import FacePresenceEngine
from app.engines.mirroring import MirroringEngine
from app.engines.provenance import ProvenanceEngine
from app.engines.tampering import TamperingScreeningEngine
from app.main import app, rate_limiter
from app.models import AnalysisJob, Video
from app.services.aggregator import build_aggregated_report
from app.services.sampler import SampledFrame
from app.services.worker import JobManager


def _video_snapshot() -> dict:
    return {
        "sha256": "0" * 64,
        "container_format": "mp4",
        "video_codec": "mpeg4",
        "audio_codec": None,
        "width": 320,
        "height": 240,
        "fps": 10.0,
        "duration_seconds": 1.0,
        "thumbnails": [],
    }


def _make_text_frame(text: str, *, mirrored: bool = False) -> np.ndarray:
    img = Image.new("RGB", (640, 240), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = None
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(font_path).exists():
            font = ImageFont.truetype(font_path, 68)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.text((40, 75), text, fill=(0, 0, 0), font=font)
    arr = np.asarray(img)
    if mirrored:
        arr = cv2.flip(arr, 1)
    return arr


def test_face_category_is_inconclusive_when_deepfake_model_missing() -> None:
    results = [
        EngineResult(
            engine_name="face_presence_v1",
            engine_version="1.0.0",
            category="face_manipulation",
            status="completed",
            score=0.91,
            summary="Faces detected in 5/5 frames.",
            evidence=[],
            execution_ms=10.0,
        ),
        EngineResult(
            engine_name="face_deepfake_onnx_v1",
            engine_version="1.0.0",
            category="face_manipulation",
            status="inconclusive",
            score=None,
            summary="No ONNX weights installed.",
            evidence=[],
            execution_ms=1.0,
        ),
    ]
    report = build_aggregated_report(
        phase="test",
        mode="local",
        remote_gpu_configured=False,
        video_snapshot=_video_snapshot(),
        sampled_count=5,
        total_decoded=5,
        results=results,
        stage_label="Stage 1 + Stage 2",
    )
    assert report["category_summaries"]["face_manipulation"]["verdict"] == "inconclusive"
    assert "inconclusive" in report["overall_assessment"].lower()


def test_face_category_is_inconclusive_with_only_presence_engine() -> None:
    results = [
        EngineResult(
            engine_name="face_presence_v1",
            engine_version="1.0.0",
            category="face_manipulation",
            status="completed",
            score=0.85,
            summary="Faces detected.",
            evidence=[],
            execution_ms=5.0,
        )
    ]
    report = build_aggregated_report(
        phase="stage1",
        mode="local",
        remote_gpu_configured=False,
        video_snapshot=_video_snapshot(),
        sampled_count=5,
        total_decoded=5,
        results=results,
        stage_label="Stage 1 screening",
    )
    assert report["category_summaries"]["face_manipulation"]["verdict"] == "inconclusive"


def test_static_ten_frame_clip_does_not_score_high_for_tampering() -> None:
    static_img = np.full((240, 320, 3), 120, dtype=np.uint8)
    frames = [SampledFrame(frame_index=i, timestamp_sec=round(i * 0.1, 2), rgb=static_img) for i in range(10)]
    res = TamperingScreeningEngine().analyze("static.mp4", {"sampled_frames": frames, "pts_anomalies": []})
    assert res.status == "completed"
    assert res.score == 0.0
    assert any(ev.severity == "info" and ev.details.get("mostly_static") for ev in res.evidence)


def test_mirroring_ocr_distinguishes_original_from_mirrored() -> None:
    orig_frame = _make_text_frame("SECURITY CAMERA", mirrored=False)
    flip_frame = _make_text_frame("SECURITY CAMERA", mirrored=True)

    engine = MirroringEngine(max_ocr_frames=2)
    orig_res = engine.analyze(
        "orig.mp4",
        {"sampled_frames": [SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=orig_frame)]},
    )
    flip_res = engine.analyze(
        "flip.mp4",
        {"sampled_frames": [SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=flip_frame)]},
    )

    assert orig_res.status == "completed"
    assert flip_res.status == "completed"
    assert orig_res.score is not None and flip_res.score is not None
    assert flip_res.score > 0.6
    assert orig_res.score < 0.35
    assert flip_res.score > orig_res.score


def test_mirroring_without_text_returns_inconclusive() -> None:
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    res = MirroringEngine().analyze(
        "blank.mp4",
        {"sampled_frames": [SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=blank)]},
    )
    assert res.status == "inconclusive"
    assert res.score is None


def test_provenance_parses_verified_c2pa_manifest_via_sdk(tmp_path: Path) -> None:
    dummy = tmp_path / "signed.mp4"
    dummy.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    class FakeReader:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def json(self):
            return '{"active_manifest": "m1", "validation_status": []}'

        def get_active_manifest(self):
            return {
                "claim_generator": "TestAI/1.0",
                "assertions": [
                    {
                        "label": "c2pa.actions",
                        "data": {
                            "actions": [
                                {
                                    "action": "c2pa.created",
                                    "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                                }
                            ]
                        },
                    }
                ],
            }

        def get_validation_state(self):
            return "Valid"

        def get_validation_results(self):
            return {}

    import c2pa

    with patch.object(c2pa, "Reader", FakeReader):
        res = ProvenanceEngine().analyze(str(dummy), {"raw_metadata": {}})
    assert res.status == "completed"
    assert res.score == 0.95
    assert any(ev.severity == "high" and "trainedAlgorithmicMedia" in ev.description for ev in res.evidence)


def test_provenance_downgrades_invalid_signature_c2pa_manifest(tmp_path: Path) -> None:
    dummy = tmp_path / "invalid_sig.mp4"
    dummy.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    class InvalidReader:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def json(self):
            return '{"active_manifest": "m1", "validation_status": [{"code": "signingCredential.untrusted"}]}'

        def get_active_manifest(self):
            return {
                "claim_generator": "FakeGen",
                "assertions": [
                    {
                        "label": "c2pa.actions",
                        "data": {"actions": [{"action": "c2pa.created", "digitalSourceType": "trainedAlgorithmicMedia"}]},
                    }
                ],
            }

        def get_validation_state(self):
            return "Invalid"

        def get_validation_results(self):
            return {}

    import c2pa

    with patch.object(c2pa, "Reader", InvalidReader):
        res = ProvenanceEngine().analyze(str(dummy), {"raw_metadata": {}})
    assert res.status == "completed"
    assert res.score == 0.55
    assert not any(ev.severity == "high" for ev in res.evidence)
    assert any("invalid" in ev.description.lower() for ev in res.evidence)


def test_face_presence_offline_fallback_missing_haar_does_not_crash() -> None:
    frames = [SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=np.zeros((240, 320, 3), dtype=np.uint8))]
    with (
        patch("app.engines.face_presence._ensure_mediapipe_model", return_value=None),
        patch.object(cv2, "data", type("DummyData", (), {"haarcascades": "/nonexistent/dir"})()),
    ):
        res = FacePresenceEngine().analyze("dummy.mp4", {"sampled_frames": frames})
    assert res.status == "inconclusive"
    assert res.score is None


def test_worker_timeout_does_not_wait_for_hanging_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_video = tmp_path / "timeout.mp4"
    fake_video.write_bytes(b"fake")
    monkeypatch.setattr(settings, "job_timeout_seconds", 0.3)

    with SessionLocal() as db:
        v = Video(
            original_filename="timeout.mp4",
            stored_path=str(fake_video),
            sha256_hash="a" * 64,
            file_size_bytes=4,
            thumbnails=[],
            raw_metadata={},
        )
        db.add(v)
        db.flush()
        j = AnalysisJob(video_id=v.id, mode="local", status="queued", stage="queued", progress=0.0)
        db.add(j)
        db.commit()
        job_id = j.id

    def slow_analyze(self, video_path, context):
        time.sleep(4.0)
        return EngineResult(
            engine_name=self.name,
            engine_version="1.0",
            category=self.category,
            status="completed",
            score=0.0,
            summary="slow",
            execution_ms=4000.0,
        )

    fake_batch = type(
        "Batch",
        (),
        {
            "frames": [SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=np.zeros((64, 64, 3), dtype=np.uint8))],
            "total_decoded_frames": 1,
            "pts_anomalies": [],
        },
    )()

    jm = JobManager()
    t0 = time.monotonic()
    with (
        patch("app.services.worker.sample_video_frames", return_value=fake_batch),
        patch("app.services.worker.ProvenanceEngine.analyze", slow_analyze),
    ):
        jm._run_job(job_id, threading.Event())
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0, f"Timeout blocked waiting for hanging engine ({elapsed:.2f}s)"
    with SessionLocal() as db:
        refreshed = db.get(AnalysisJob, job_id)
        assert refreshed is not None
        assert refreshed.status == "failed"
        assert "timeout" in (refreshed.error_message or "").lower()


def test_worker_does_not_overwrite_cancelled_job() -> None:
    with SessionLocal() as db:
        v = Video(
            original_filename="cancel.mp4",
            stored_path="cancel.mp4",
            sha256_hash="b" * 64,
            file_size_bytes=4,
            thumbnails=[],
            raw_metadata={},
        )
        db.add(v)
        db.flush()
        j = AnalysisJob(
            video_id=v.id,
            mode="local",
            status="cancelled",
            stage="cancelled",
            progress=0.5,
            completed_at=datetime.now(timezone.utc),
        )
        db.add(j)
        db.commit()
        job_id = j.id

    jm = JobManager()
    updated = jm._update_job(
        job_id,
        status="completed",
        stage="completed",
        progress=1.0,
        final_result={"overall_assessment": "should not overwrite"},
        completed_at=datetime.now(timezone.utc),
    )
    assert updated is False
    with SessionLocal() as db:
        refreshed = db.get(AnalysisJob, job_id)
        assert refreshed is not None
        assert refreshed.status == "cancelled"
        assert refreshed.final_result is None


def test_api_key_auth_and_rate_limiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "api_key", "super-secret-key")
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_per_minute", 10)
    rate_limiter.reset()

    with TestClient(app) as client:
        # Health stays public
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["auth_enabled"] is True

        # Protected endpoints require key
        assert client.get("/api/videos").status_code == 401
        assert client.get("/api/videos", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/api/videos", headers={"X-API-Key": "super-secret-key"}).status_code == 200
        assert client.get("/api/videos", headers={"Authorization": "Bearer super-secret-key"}).status_code == 200

        # WebSocket rejects unauthorized connections
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/api/jobs/00000000-0000-0000-0000-000000000000/ws"):
                pass

        # Rate limiter enforces configured ceiling and returns Retry-After
        monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
        rate_limiter.reset()
        assert client.get("/api/videos", headers={"X-API-Key": "super-secret-key"}).status_code == 200
        assert client.get("/api/videos", headers={"X-API-Key": "super-secret-key"}).status_code == 200
        rate_limited = client.get("/api/videos", headers={"X-API-Key": "super-secret-key"})
        assert rate_limited.status_code == 429
        assert "retry-after" in {k.lower() for k in rate_limited.headers.keys()}


def test_tests_do_not_write_to_repo_database() -> None:
    repo_db = BASE_DIR / "data" / "verityai.db"
    assert not repo_db.exists(), f"Test suite touched real DB at {repo_db}"
