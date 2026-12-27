"""Google Colab GPU Worker for VerityAI Mode B (hybrid_gpu).

Run in a Google Colab GPU runtime:
    !pip install fastapi uvicorn onnxruntime-gpu pillow numpy pyngrok huggingface_hub
    !python verity_colab_worker.py
"""

import base64
import io
import os
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel
import uvicorn

API_KEY = os.environ.get("VERITY_COLAB_API_KEY", "")

app = FastAPI(title="VerityAI Colab GPU Worker")

FACE_MODEL_PATH = hf_hub_download(
    repo_id="onnx-community/Deep-Fake-Detector-v2-Model-ONNX",
    filename="onnx/model.onnx",
)
AIGEN_MODEL_PATH = hf_hub_download(
    repo_id="onnx-community/ai-image-detect-distilled-ONNX",
    filename="onnx/model.onnx",
)

PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
FACE_SESSION = ort.InferenceSession(FACE_MODEL_PATH, providers=PROVIDERS)
AIGEN_SESSION = ort.InferenceSession(AIGEN_MODEL_PATH, providers=PROVIDERS)


class FaceBatchRequest(BaseModel):
    crops_b64: list[str]


class FrameBatchRequest(BaseModel):
    frames_b64: list[str]


def _verify_auth(authorization: Optional[str]) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")


def _preprocess_b64_batch(images_b64: list[str], size: int = 224) -> np.ndarray:
    arrs = []
    for b64 in images_b64:
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5  # ViT [-1, 1] normalization
        arrs.append(np.transpose(arr, (2, 0, 1)))
    return np.stack(arrs, axis=0)


def _softmax_idx(logits: np.ndarray, class_idx: int) -> list[float]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    return [float(p) for p in probs[:, class_idx]]


@app.get("/health")
def health():
    return {"status": "ok", "providers": FACE_SESSION.get_providers()}


@app.post("/infer/face_deepfake")
def infer_face_deepfake(payload: FaceBatchRequest, authorization: Optional[str] = Header(default=None)):
    _verify_auth(authorization)
    if not payload.crops_b64:
        return {"scores": []}
    batch = _preprocess_b64_batch(payload.crops_b64)
    inp_name = FACE_SESSION.get_inputs()[0].name
    logits = FACE_SESSION.run(None, {inp_name: batch})[0]
    return {"scores": _softmax_idx(logits, class_idx=1)}  # 1 = Deepfake


@app.post("/infer/ai_generated")
def infer_ai_generated(payload: FrameBatchRequest, authorization: Optional[str] = Header(default=None)):
    _verify_auth(authorization)
    if not payload.frames_b64:
        return {"scores": []}
    batch = _preprocess_b64_batch(payload.frames_b64)
    inp_name = AIGEN_SESSION.get_inputs()[0].name
    logits = AIGEN_SESSION.run(None, {inp_name: batch})[0]
    return {"scores": _softmax_idx(logits, class_idx=0)}  # 0 = fake


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8001"))
    ngrok_token = os.environ.get("NGROK_AUTHTOKEN")
    if ngrok_token:
        from pyngrok import ngrok

        ngrok.set_auth_token(ngrok_token)
        public_url = ngrok.connect(port).public_url
        print(f"VERITY_REMOTE_GPU_WORKER_URL={public_url}")
    uvicorn.run(app, host="0.0.0.0", port=port)
