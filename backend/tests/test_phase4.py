"""Phase 4 integration tests: AI-generated video detection (FFT heuristics + ONNX classifier)."""

from pathlib import Path
import time

import av
from fastapi.testclient import TestClient
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from app.config import settings
from app.engines.ai_generated import AIGenDetectionEngine
from app.main import app
from app.services.sampler import SampledFrame


def _create_tiny_aigen_onnx(path: Path) -> None:
    """Create a valid 2-class ONNX classifier [N, 3, 64, 64] -> [N, 2] biased toward class 1."""
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 64, 64])
    y_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 2])

    pool = helper.make_node("GlobalAveragePool", inputs=["input"], outputs=["pooled"])
    flat = helper.make_node("Flatten", inputs=["pooled"], outputs=["flat"], axis=1)
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [3, 2], vals=[2.0, -1.0, 2.0, -1.0, 2.0, -1.0])
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [2], vals=[1.0, 0.0])
    gemm = helper.make_node("Gemm", inputs=["flat", "W", "B"], outputs=["logits"])

    graph = helper.make_graph([pool, flat, gemm], "tiny_ai_gen", [x_info], [y_info], initializer=[w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _create_synthetic_mp4(path: Path) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 320
        stream.height = 240
        stream.pix_fmt = "yuv420p"
        for i in range(6):
            img = np.full((240, 320, 3), 120 + i * 10, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_aigen_engine_with_onnx_flags_synthetic_interval(tmp_path: Path) -> None:
    onnx_path = tmp_path / "ai_gen_classifier.onnx"
    _create_tiny_aigen_onnx(onnx_path)

    frames = [
        SampledFrame(frame_index=i, timestamp_sec=round(i * 0.2, 2), rgb=np.full((240, 320, 3), 220, dtype=np.uint8))
        for i in range(4)
    ]
    engine = AIGenDetectionEngine(model_path=onnx_path, batch_size=2)
    res = engine.analyze("dummy.mp4", {"sampled_frames": frames, "mode": "local"})

    assert res.status == "completed"
    assert res.score is not None and res.score >= 0.55
    assert len(res.evidence) >= 1
    assert "local_onnx:ai_gen_classifier.onnx" in res.evidence[0].description


def test_phase4_pipeline_includes_ai_gen_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")

    sample_mp4 = tmp_path / "aigen_pipe.mp4"
    _create_synthetic_mp4(sample_mp4)

    with TestClient(app) as client:
        with sample_mp4.open("rb") as f:
            resp = client.post("/api/videos/upload", files={"file": ("aigen_pipe.mp4", f, "video/mp4")})
        assert resp.status_code == 201
        job_id = resp.json()["job"]["id"]
        video_id = resp.json()["video"]["id"]

        for _ in range(60):
            job_data = client.get(f"/api/jobs/{job_id}").json()
            if job_data["status"] == "completed":
                final = job_data["final_result"]
                names = [e["engine_name"] for e in final["engines"]]
                assert "ai_gen_detector_v1" in names
                break
            time.sleep(0.1)
        else:
            pytest.fail("Phase 4 job did not complete in time")

        client.delete(f"/api/videos/{video_id}")
