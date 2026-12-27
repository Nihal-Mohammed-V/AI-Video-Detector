"""Phase 6 integration tests: evidence aggregation, timeline markers, and JSON/HTML export."""

from pathlib import Path
import time

import av
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import settings
from app.main import app


def _create_synthetic_mp4(path: Path) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"
        for i in range(6):
            img = np.full((240, 320, 3), 80 + i * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_phase6_aggregation_timeline_and_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")

    sample_mp4 = tmp_path / "phase6.mp4"
    _create_synthetic_mp4(sample_mp4)

    with TestClient(app) as client:
        with sample_mp4.open("rb") as f:
            resp = client.post("/api/videos/upload", files={"file": ("phase6.mp4", f, "video/mp4")})
        assert resp.status_code == 201
        job_id = resp.json()["job"]["id"]
        video_id = resp.json()["video"]["id"]

        for _ in range(60):
            job_data = client.get(f"/api/jobs/{job_id}").json()
            if job_data["status"] == "completed":
                final = job_data["final_result"]
                assert "category_summaries" in final
                assert "timeline_markers" in final
                assert "provenance" in final["category_summaries"]
                break
            time.sleep(0.1)
        else:
            pytest.fail("Phase 6 job did not complete in time")

        json_resp = client.get(f"/api/jobs/{job_id}/export/json")
        assert json_resp.status_code == 200
        assert json_resp.headers["content-type"] == "application/json"
        assert json_resp.json()["job_id"] == job_id

        html_resp = client.get(f"/api/jobs/{job_id}/export/html")
        assert html_resp.status_code == 200
        assert "VerityAI Forensic Investigation Report" in html_resp.text

        client.delete(f"/api/videos/{video_id}")
