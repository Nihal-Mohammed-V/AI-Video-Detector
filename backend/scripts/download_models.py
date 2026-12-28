#!/usr/bin/env python3
"""Download VerityAI local model weights into backend/models/.

Models referenced in colab/verity_colab_worker.py and face_presence.py:
  - face_deepfake.onnx: onnx-community/Deep-Fake-Detector-v2-Model-ONNX (onnx/model.onnx)
  - ai_gen_classifier.onnx: onnx-community/ai-image-detect-distilled-ONNX (onnx/model.onnx)
  - blaze_face_short_range.tflite: MediaPipe BlazeFace short-range detector

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --only face_deepfake blazeface
    python scripts/download_models.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BACKEND_DIR / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"

MODEL_SPECS: dict[str, dict[str, str]] = {
    "face_deepfake": {
        "kind": "hf",
        "repo_id": "onnx-community/Deep-Fake-Detector-v2-Model-ONNX",
        "filename": "onnx/model.onnx",
        "target": "face_deepfake.onnx",
        "description": "Face deepfake classifier (class index 1 = Deepfake)",
    },
    "ai_gen": {
        "kind": "hf",
        "repo_id": "onnx-community/ai-image-detect-distilled-ONNX",
        "filename": "onnx/model.onnx",
        "target": "ai_gen_classifier.onnx",
        "description": "AI-generated image/frame classifier (class index 0 = fake)",
    },
    "blazeface": {
        "kind": "url",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
        ),
        "target": "blaze_face_short_range.tflite",
        "description": "MediaPipe BlazeFace short-range face detector",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_onnx_loadable(path: Path) -> tuple[bool, str]:
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        return True, f"input={inp.name}{inp.shape}, output={out.name}{out.shape}"
    except Exception as exc:
        return False, str(exc)


def download_from_hf(repo_id: str, filename: str, dest: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=repo_id, filename=filename)
        shutil.copy2(cached, dest)
        return
    except ImportError:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        print(f"  huggingface_hub not installed; downloading directly from {url}")
        _download_url(url, dest)


def _download_url(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "VerityAI-ModelDownloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def load_manifest() -> dict[str, object]:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"models": {}}


def save_manifest(manifest: dict[str, object]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download VerityAI local model weights.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(MODEL_SPECS.keys()),
        help="Download only the specified model(s).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists.")
    parser.add_argument("--check", action="store_true", help="Verify installed models without downloading.")
    args = parser.parse_args()

    selected = args.only or list(MODEL_SPECS.keys())
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.check:
        all_ok = True
        for key in selected:
            spec = MODEL_SPECS[key]
            dest = MODELS_DIR / spec["target"]
            if not dest.exists():
                print(f"[MISSING] {key}: {dest}")
                all_ok = False
                continue
            size_mb = dest.stat().st_size / (1024 * 1024)
            digest = sha256_file(dest)[:12]
            if dest.suffix == ".onnx":
                ok, detail = verify_onnx_loadable(dest)
                status = "OK" if ok else "INVALID"
                if not ok:
                    all_ok = False
                print(f"[{status}] {key}: {dest.name} ({size_mb:.1f} MB, sha256={digest}...) — {detail}")
            else:
                print(f"[OK] {key}: {dest.name} ({size_mb:.1f} MB, sha256={digest}...)")
        return 0 if all_ok else 1

    manifest = load_manifest()
    models_entry = manifest.setdefault("models", {})
    assert isinstance(models_entry, dict)

    failures: list[str] = []
    for key in selected:
        spec = MODEL_SPECS[key]
        dest = MODELS_DIR / spec["target"]
        print(f"==> {key}: {spec['description']}")

        if dest.exists() and not args.force:
            print(f"  Already exists at {dest} (use --force to re-download).")
        else:
            try:
                if spec["kind"] == "hf":
                    print(f"  Downloading {spec['repo_id']} :: {spec['filename']} ...")
                    download_from_hf(spec["repo_id"], spec["filename"], dest)
                else:
                    print(f"  Downloading {spec['url']} ...")
                    _download_url(spec["url"], dest)
            except Exception as exc:
                print(f"  [ERROR] Failed to download {key}: {exc}")
                failures.append(key)
                continue

        if not dest.exists() or dest.stat().st_size == 0:
            print(f"  [ERROR] Downloaded file is empty: {dest}")
            failures.append(key)
            continue

        info: dict[str, object] = {
            "target": spec["target"],
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "source": f"{spec['repo_id']}/{spec['filename']}" if spec["kind"] == "hf" else spec["url"],
        }

        if dest.suffix == ".onnx":
            ok, detail = verify_onnx_loadable(dest)
            info["verified"] = ok
            info["io_signature"] = detail
            if not ok:
                print(f"  [WARN] File downloaded but ONNX Runtime check failed: {detail}")
                failures.append(key)
            else:
                print(f"  [OK] Saved to {dest} ({info['size_bytes'] / (1024 * 1024):.1f} MB) — {detail}")
        else:
            info["verified"] = True
            print(f"  [OK] Saved to {dest} ({info['size_bytes'] / 1024:.1f} KB)")

        models_entry[key] = info

    save_manifest(manifest)
    print(f"Manifest written to {MANIFEST_PATH}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
