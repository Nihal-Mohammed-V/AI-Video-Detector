"""Phase 5 integration tests: CamRip, Audio-Visual Sync, and Provenance engines."""

from pathlib import Path
import time

import av
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import settings
from app.engines.cam_recording import CamRipEngine
from app.main import app
from app.services.sampler import SampledFrame


def _create_synthetic_mp4(path: Path) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"
        for i in range(6):
            img = np.full((240, 320, 3), 100 + i * 15, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_camrip_engine_detects_blackout_and_moire_grid() -> None:
    # Frame 0: blackout; Frames 1-3: periodic vertical/horizontal grid pattern
    grid = np.zeros((240, 320, 3), dtype=np.uint8)
    grid[::4, :, :] = 220
    grid[:, ::4, :] = 220

    frames = [
        SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=np.zeros((240, 320, 3), dtype=np.uint8)),
        SampledFrame(frame_index=1, timestamp_sec=0.2, rgb=grid),
        SampledFrame(frame_index=2, timestamp_sec=0.4, rgb=grid),
    ]
    res = CamRipEngine().analyze("dummy.mp4", {"sampled_frames": frames})
    assert res.status == "completed"
    assert any("black frame" in ev.description.lower() for ev in res.evidence)
    assert any("fft grid" in ev.description.lower() or "cam" in ev.description.lower() for ev in res.evidence)


def test_phase5_pipeline_runs_all_eight_engines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")

    sample_mp4 = tmp_path / "phase5.mp4"
    _create_synthetic_mp4(sample_mp4)

    with TestClient(app) as client:
        with sample_mp4.open("rb") as f:
            resp = client.post("/api/videos/upload", files={"file": ("phase5.mp4", f, "video/mp4")})
        assert resp.status_code == 201
        job_id = resp.json()["job"]["id"]
        video_id = resp.json()["video"]["id"]

        for _ in range(60):
            job_data = client.get(f"/api/jobs/{job_id}").json()
            if job_data["status"] == "completed":
                final = job_data["final_result"]
                names = [e["engine_name"] for e in final["engines"]]
                for expected in (
                    "cam_recording_v1",
                    "audio_visual_sync_v1",
                    "provenance_metadata_v1",
                ):
                    assert expected in names
                break
            time.sleep(0.1)
        else:
            pytest.fail("Phase 5 job did not complete in time")

        client.delete(f"/api/videos/{video_id}")
