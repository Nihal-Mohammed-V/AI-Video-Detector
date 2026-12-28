"""Phase 7 integration tests: security headers, UUID validation, ONNX session caching, and parallelism."""

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from app.config import settings
from app.engines.face_deepfake import _get_cached_session
from app.engines.provenance import ProvenanceEngine
from app.main import app


def _create_tiny_onnx(path: Path) -> None:
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 32, 32])
    y_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 2])
    pool = helper.make_node("GlobalAveragePool", inputs=["input"], outputs=["pooled"])
    flat = helper.make_node("Flatten", inputs=["pooled"], outputs=["flat"], axis=1)
    w_init = helper.make_tensor("W", TensorProto.FLOAT, [3, 2], vals=[0.1, 0.2, 0.1, 0.2, 0.1, 0.2])
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [2], vals=[0.0, 0.0])
    gemm = helper.make_node("Gemm", inputs=["flat", "W", "B"], outputs=["logits"])
    graph = helper.make_graph([pool, flat, gemm], "tiny_cache_test", [x_info], [y_info], initializer=[w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, str(path))


def test_security_headers_and_uuid_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", tmp_path / "data" / "thumbnails")

    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "no-referrer"

        bad = client.get("/api/videos/not-a-valid-uuid")
        assert bad.status_code == 400


def test_onnx_session_cache_reuses_instance(tmp_path: Path) -> None:
    onnx_path = tmp_path / "cached.onnx"
    _create_tiny_onnx(onnx_path)
    s1 = _get_cached_session(onnx_path)
    s2 = _get_cached_session(onnx_path)
    assert s1 is s2
    out = s1.run(None, {"input": np.zeros((1, 3, 32, 32), dtype=np.float32)})[0]
    assert out.shape == (1, 2)


def test_c2pa_spoofed_bytes_are_not_trusted_as_verified_ai(tmp_path: Path) -> None:
    fake_mp4 = tmp_path / "c2pa_spoof.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"jumbc2pa" + b"c2pa.actions" + b"trainedAlgorithmicMedia" + b"Google")
    res = ProvenanceEngine().analyze(str(fake_mp4), {"raw_metadata": {}})
    assert res.status == "completed"
    assert res.score is not None and res.score < 0.3
    assert not any(ev.severity == "high" for ev in res.evidence)
    assert any("untrusted" in ev.description.lower() or "no valid c2pa" in ev.description.lower() for ev in res.evidence)
