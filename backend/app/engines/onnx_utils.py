"""Shared ONNX Runtime session caching, preprocessing, and batched inference helpers."""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

_SESSION_CACHE: dict[tuple[str, float], ort.InferenceSession] = {}


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a model file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_cached_session(model_path: Path) -> ort.InferenceSession:
    """Return a cached CPU ONNX Runtime session keyed by resolved path and mtime."""
    key = (str(model_path.resolve()), model_path.stat().st_mtime)
    if key not in _SESSION_CACHE:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESSION_CACHE[key] = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _SESSION_CACHE[key]


def softmax_class_prob(logits: np.ndarray, class_index: int = 1) -> np.ndarray:
    """Convert raw 1- or 2-class logits into [0, 1] probability for `class_index`."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[1] == 1:
        return 1.0 / (1.0 + np.exp(-np.clip(arr[:, 0], -20.0, 20.0)))
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    idx = class_index if 0 <= class_index < probs.shape[1] else 0
    return probs[:, idx]


def run_batched_image_onnx(
    model_path: Path,
    rgb_images: list[np.ndarray],
    *,
    fake_index: int,
    batch_size: int = 8,
) -> tuple[list[float], str]:
    """Run batched ONNX image classification with automatic NCHW/NHWC and ViT normalization."""
    sess = get_cached_session(model_path)
    inp = sess.get_inputs()[0]
    inp_shape = inp.shape
    nhwc = len(inp_shape) == 4 and (inp_shape[3] == 3 or str(inp_shape[3]) == "3")
    nchw = not nhwc

    target_h = 224
    target_w = 224
    if len(inp_shape) == 4:
        h_dim = inp_shape[2] if nchw else inp_shape[1]
        w_dim = inp_shape[3] if nchw else inp_shape[2]
        if isinstance(h_dim, int) and h_dim > 0:
            target_h = h_dim
        if isinstance(w_dim, int) and w_dim > 0:
            target_w = w_dim

    use_vit_norm = inp.name == "pixel_values"
    scores: list[float] = []
    for i in range(0, len(rgb_images), batch_size):
        batch_imgs = rgb_images[i : i + batch_size]
        resized = [
            np.asarray(Image.fromarray(img).resize((target_w, target_h)), dtype=np.float32) / 255.0
            for img in batch_imgs
        ]
        arr = np.stack(resized, axis=0)
        if use_vit_norm:
            arr = (arr - 0.5) / 0.5
        if nchw:
            arr = np.transpose(arr, (0, 3, 1, 2))
        out = sess.run(None, {inp.name: arr})[0]
        probs = softmax_class_prob(out, class_index=fake_index)
        scores.extend([float(p) for p in probs])

    checksum = file_sha256(model_path)[:12]
    return scores, f"local_onnx:{model_path.name}@{checksum}"
