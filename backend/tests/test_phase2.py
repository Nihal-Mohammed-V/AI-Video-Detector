"""Phase 2 integration tests: Stage 1 tampering, mirroring, and face presence screening."""

from pathlib import Path
import time

import av
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import settings
from app.main import app


def _create_cut_and_duplicate_mp4(path: Path) -> None:
    """Generate a synthetic MP4 with duplicate frames and an abrupt scene cut."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"

        # 6 identical dark blue frames (triggers duplicate frame cue)
        blue = np.zeros((240, 320, 3), dtype=np.uint8)
        blue[:, :, 2] = 180
        for _ in range(6):
            frame = av.VideoFrame.from_ndarray(blue, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)

        # 6 bright yellow/white frames with checkerboard (triggers abrupt scene cut)
        bright = np.full((240, 320, 3), 240, dtype=np.uint8)
        bright[::16, ::16] = 20
        for _ in range(6):
            frame = av.VideoFrame.from_ndarray(bright, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)

        for pkt in stream.encode():
            container.mux(pkt)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")
    with TestClient(app) as test_client:
        yield test_client


def test_phase2_stage1_engines_run_and_flag_scene_cut(client: TestClient, tmp_path: Path) -> None:
    sample_mp4 = tmp_path / "cut_test.mp4"
    _create_cut_and_duplicate_mp4(sample_mp4)

    with sample_mp4.open("rb") as f:
        resp = client.post("/api/videos/upload", files={"file": ("cut_test.mp4", f, "video/mp4")})

    assert resp.status_code == 201, resp.text
    job_id = resp.json()["job"]["id"]
    video_id = resp.json()["video"]["id"]

    final_report = None
    for _ in range(40):
        job_resp = client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        if job_data["status"] == "completed":
            final_report = job_data["final_result"]
            break
        if job_data["status"] == "failed":
            pytest.fail(f"Job failed: {job_data.get('error_message')}")
        time.sleep(0.15)
    else:
        pytest.fail("Phase 2 job did not complete in time")

    assert "tampering_screening_v1" in [e["engine_name"] for e in final_report["engines"]]
    engine_names = [e["engine_name"] for e in final_report["engines"]]
    for expected in ("tampering_screening_v1", "mirroring_screening_v1", "face_presence_v1"):
        assert expected in engine_names

    tamper_engine = final_report["engines"][0]
    assert tamper_engine["status"] == "completed"
    assert len(tamper_engine["evidence"]) >= 1
    assert any("scene transition" in ev["description"].lower() for ev in tamper_engine["evidence"])

    client.delete(f"/api/videos/{video_id}")
