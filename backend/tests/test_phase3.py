"""Phase 3 integration tests: IOU face tracking and ONNX Runtime FaceDeepfakeEngine."""

from pathlib import Path
import time

import av
from fastapi.testclient import TestClient
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from app.config import settings
from app.engines.face_deepfake import FaceDeepfakeEngine
from app.main import app
from app.services.face_tracker import build_face_tracks
from app.services.sampler import SampledFrame


def _create_tiny_face_onnx(path: Path) -> None:
    """Create a valid 2-class ONNX model (input: [N, 3, 64, 64] -> output: [N, 2])."""
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 64, 64])
    y_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 2])

    # GlobalAveragePool -> Flatten -> Gemm to 2 logits
    pool = helper.make_node("GlobalAveragePool", inputs=["input"], outputs=["pooled"])
    flat = helper.make_node("Flatten", inputs=["pooled"], outputs=["flat"], axis=1)

    w_init = helper.make_tensor(
        "W",
        TensorProto.FLOAT,
        [3, 2],
        vals=[-0.5, 0.8, 0.2, 0.3, -0.1, 0.4],
    )
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [2], vals=[0.0, 0.2])
    gemm = helper.make_node("Gemm", inputs=["flat", "W", "B"], outputs=["logits"])

    graph = helper.make_graph([pool, flat, gemm], "tiny_face_deepfake", [x_info], [y_info], initializer=[w_init, b_init])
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
            img = np.full((240, 320, 3), 100 + i * 10, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_face_tracker_and_onnx_batch_inference(tmp_path: Path) -> None:
    onnx_path = tmp_path / "face_deepfake.onnx"
    _create_tiny_face_onnx(onnx_path)

    detections = [
        {"frame_index": 0, "timestamp_sec": 0.0, "faces": [{"x": 50, "y": 40, "w": 60, "h": 60, "confidence": 0.92}]},
        {"frame_index": 1, "timestamp_sec": 0.2, "faces": [{"x": 54, "y": 42, "w": 60, "h": 60, "confidence": 0.90}]},
    ]
    tracks = build_face_tracks(detections)
    assert len(tracks) == 1
    assert len(tracks[0].samples) == 2

    frames = [
        SampledFrame(frame_index=0, timestamp_sec=0.0, rgb=np.full((240, 320, 3), 200, dtype=np.uint8)),
        SampledFrame(frame_index=1, timestamp_sec=0.2, rgb=np.full((240, 320, 3), 210, dtype=np.uint8)),
    ]
    engine = FaceDeepfakeEngine(model_path=onnx_path, batch_size=4)
    res = engine.analyze("dummy.mp4", {"sampled_frames": frames, "face_detections": detections, "mode": "local"})

    assert res.status == "completed"
    assert res.score is not None and 0.0 <= res.score <= 1.0
    assert len(res.evidence) == 1
    assert "local_onnx:face_deepfake.onnx" in res.evidence[0].description


def test_phase3_pipeline_runs_stage1_and_stage2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")

    sample_mp4 = tmp_path / "no_face.mp4"
    _create_synthetic_mp4(sample_mp4)

    with TestClient(app) as client:
        with sample_mp4.open("rb") as f:
            resp = client.post("/api/videos/upload", files={"file": ("no_face.mp4", f, "video/mp4")})
        assert resp.status_code == 201
        job_id = resp.json()["job"]["id"]
        video_id = resp.json()["video"]["id"]

        for _ in range(60):
            job_data = client.get(f"/api/jobs/{job_id}").json()
            if job_data["status"] == "completed":
                final = job_data["final_result"]
                names = [e["engine_name"] for e in final["engines"]]
                assert "face_deepfake_onnx_v1" in names
                df_engine = next(e for e in final["engines"] if e["engine_name"] == "face_deepfake_onnx_v1")
                assert df_engine["status"] == "skipped"
                break
            time.sleep(0.1)
        else:
            pytest.fail("Phase 3 job did not complete in time")

        client.delete(f"/api/videos/{video_id}")
