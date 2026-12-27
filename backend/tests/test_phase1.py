"""Phase 1 integration tests: synthetic video -> upload -> PyAV metadata + 3 thumbnails -> job completion."""

from pathlib import Path
import time

import av
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import settings
from app.main import app


def _create_synthetic_mp4(path: Path, num_frames: int = 10, fps: int = 10) -> None:
    """Generate a valid synthetic MP4 test clip using PyAV."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"

        for i in range(num_frames):
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 25) % 255
            img[:, :, 1] = 80
            img[:, :, 2] = 160
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_upload_extracts_metadata_and_three_thumbnails(client: TestClient, tmp_path: Path) -> None:
    sample_mp4 = tmp_path / "sample.mp4"
    _create_synthetic_mp4(sample_mp4, num_frames=10, fps=10)

    with sample_mp4.open("rb") as f:
        resp = client.post("/api/videos/upload", files={"file": ("sample.mp4", f, "video/mp4")})

    assert resp.status_code == 201, resp.text
    payload = resp.json()
    video = payload["video"]
    job = payload["job"]

    assert video["original_filename"] == "sample.mp4"
    assert video["width"] == 320
    assert video["height"] == 240
    assert video["video_codec"] == "mpeg4"
    assert len(video["sha256_hash"]) == 64
    assert len(video["thumbnails"]) == 3

    # Verify thumbnails are downloadable JPEGs
    for thumb_url in video["thumbnails"]:
        thumb_resp = client.get(thumb_url)
        assert thumb_resp.status_code == 200
        assert thumb_resp.headers["content-type"] == "image/jpeg"

    # Poll job until background worker completes
    for _ in range(60):
        job_resp = client.get(f"/api/jobs/{job['id']}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        if job_data["status"] == "completed":
            assert job_data["progress"] == 1.0
            assert job_data["final_result"]["metadata_summary"]["sha256"] == video["sha256_hash"]
            break
        time.sleep(0.1)
    else:
        pytest.fail("Background job did not complete in time")

    # Verify cleanup on delete
    del_resp = client.delete(f"/api/videos/{video['id']}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/videos/{video['id']}").status_code == 404
