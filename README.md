# VerityAI

Local-first, multi-engine video forensics platform for technical investigators, built with **FastAPI**, **Next.js**, **PyAV**, **OpenCV**, **MediaPipe**, **Tesseract OCR**, **c2pa-python**, and **ONNX Runtime**.

![VerityAI Workbench](docs/screenshots/verityai-workbench.png)

![VerityAI Engine Findings](docs/screenshots/verityai-report-details.png)

> **License:** [MIT](LICENSE) · **Sample Report:** [HTML](docs/sample-report.html) | [JSON](docs/sample-report.json) · **Evaluation Notes:** [docs/evaluation-report.md](docs/evaluation-report.md)

---

## 1. Installation & Quick Start

### Prerequisites
- **Python 3.11 or 3.12**
- **Node.js 20+** and `npm`
- **Tesseract OCR** (required for reversed-text mirroring detection; without it, mirroring reports `inconclusive`):
  - **Ubuntu / Debian:** `sudo apt-get install tesseract-ocr`
  - **macOS (Homebrew):** `brew install tesseract`
  - **Windows:** install from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add it to `PATH`

### Clone & Install

```bash
git clone https://github.com/Nihal-Mohammed-V/AI-Video-Detector.git
cd AI-Video-Detector
```

#### Backend Setup (Linux / macOS)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

#### Backend Setup (Windows PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

#### Download Local Model Weights (Recommended)
No large binary weights are committed to git. Download the two Hugging Face ONNX classifiers (same models used by [colab/verity_colab_worker.py](colab/verity_colab_worker.py)) and the MediaPipe BlazeFace detector:

```bash
cd backend
python scripts/download_models.py
# Verify installed weights and ONNX Runtime I/O signatures:
python scripts/download_models.py --check
```

Downloads to `backend/models/` (gitignored):
- `face_deepfake.onnx` (~328 MB) — `onnx-community/Deep-Fake-Detector-v2-Model-ONNX` (`onnx/model.onnx`)
- `ai_gen_classifier.onnx` (~56 MB) — `onnx-community/ai-image-detect-distilled-ONNX` (`onnx/model.onnx`)
- `blaze_face_short_range.tflite` (~224 KB) — MediaPipe BlazeFace short-range detector

If model weights are absent, engines report `inconclusive` (instead of a misleading `clean` verdict) with explicit limitations.

#### Frontend Setup
```bash
cd frontend
npm install
```

---

## 2. Running Locally

### Terminal 1 — FastAPI Backend
```bash
cd backend
# Linux/macOS: source .venv/bin/activate
# Windows:     .\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### Terminal 2 — Next.js Frontend
```bash
cd frontend
npm run dev
```
- Open `http://localhost:3000` in your browser.
- Production build:
  ```bash
  npm run build
  npm run start
  ```

---

## 3. Architecture Overview

### Stage 1: Fast Screening
- **Ingest & Metadata** ([storage.py](backend/app/services/storage.py), [media.py](backend/app/services/media.py)): Streams uploads safely, computes SHA-256 digest, extracts container/stream metadata via PyAV, and saves the first 3 frames as JPEG thumbnails.
- **Single-Pass Sampler** ([sampler.py](backend/app/services/sampler.py)): Decodes up to 96 evenly spaced frames (max 640px width) while checking presentation timestamps (PTS) for non-monotonic jumps or gaps.
- **`tampering_screening_v1`** ([tampering.py](backend/app/engines/tampering.py)): 64-bit dHash duplicate-frame check (treats uniformly static clips as informational instead of tampering), grayscale histogram + L1 abrupt scene-cut detection, and PTS irregularity reporting.
- **`mirroring_screening_v1`** ([mirroring.py](backend/app/engines/mirroring.py)): Tesseract OCR text-reversal comparison across upright vs. horizontally flipped frames. Returns `inconclusive` when no readable text or OCR backend is available.
- **`face_presence_v1`** ([face_presence.py](backend/app/engines/face_presence.py)): MediaPipe Tasks BlazeFace detector with safe OpenCV Haar Cascade fallback (OpenCV pinned `<5.0` so cascade XMLs are bundled; returns `inconclusive` if missing).

### Stage 2: Bounded Parallel Deep Analysis
- **`face_deepfake_onnx_v1`** ([face_deepfake.py](backend/app/engines/face_deepfake.py), [face_tracker.py](backend/app/services/face_tracker.py)): IOU face tracking + batched ONNX Runtime inference (`backend/models/face_deepfake.onnx`) or Mode B remote GPU hook.
- **`ai_gen_detector_v1`** ([ai_generated.py](backend/app/engines/ai_generated.py)): 2D FFT spectral peakiness + temporal high-pass shimmer heuristics, fused with optional ONNX classifier (`backend/models/ai_gen_classifier.onnx`) or Mode B remote GPU hook.
- **`cam_recording_v1`** ([cam_recording.py](backend/app/engines/cam_recording.py)): Mid-band moiré grid FFT spike detection, alternating brightness flicker, and blackout-frame detection.
- **`audio_visual_sync_v1`** ([audio_visual.py](backend/app/engines/audio_visual.py)): Audio/video stream duration drift and RMS energy check via PyAV.
- **`provenance_metadata_v1`** ([provenance.py](backend/app/engines/provenance.py)): Official **`c2pa-python`** SDK manifest parsing & cryptographic validation (`validation_state`) plus editing/encoding software tag inspection. Raw unverified marker strings are never trusted as verified AI declarations.

### Aggregation, Reliability & Reporting
- **Aggregator** ([aggregator.py](backend/app/services/aggregator.py)): Produces `category_summaries` and sorted `timeline_markers`. Categories with any `inconclusive`/`failed` engine (or presence-only face screening) are reported as `inconclusive`, never `clean`.
- **Job Worker** ([worker.py](backend/app/services/worker.py)): Non-blocking Stage 2 timeout enforcement (`shutdown(wait=False, cancel_futures=True)`) and guarded state updates so cancelled jobs are never overwritten as `completed`.
- **Exports** ([jobs.py](backend/app/api/jobs.py)): Downloadable JSON (`/api/jobs/{job_id}/export/json`) and printable HTML/PDF (`/api/jobs/{job_id}/export/html`). See [docs/sample-report.html](docs/sample-report.html) and [docs/sample-report.json](docs/sample-report.json).

---

## 4. Configuration, Security & Mode B (Remote / Colab GPU)

Backend settings in [config.py](backend/app/config.py) use the `VERITY_` prefix:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VERITY_HOST` | `127.0.0.1` | Backend bind host |
| `VERITY_PORT` | `8000` | Backend bind port |
| `VERITY_MAX_UPLOAD_BYTES` | `524288000` | Max upload size (500 MB) |
| `VERITY_MAX_DURATION_SECONDS` | `300.0` | Max video duration (5 min) |
| `VERITY_JOB_TIMEOUT_SECONDS` | `90.0` | Per-job execution timeout |
| `VERITY_MAX_WORKERS` | `2` | Background job worker threads |
| `VERITY_STAGE2_CONCURRENCY` | `2` | Concurrent Stage 2 engines per job |
| `VERITY_API_KEY` | `None` | **Set before hosting!** Enables `X-API-Key` / `Bearer` auth on `/api/*` (except `/api/health`) and `?api_key=` on WebSocket |
| `VERITY_RATE_LIMIT_ENABLED` | `true` | Enables sliding-window rate limiting returning HTTP `429` + `Retry-After` |
| `VERITY_RATE_LIMIT_PER_MINUTE` | `120` | General API requests per client IP per minute |
| `VERITY_UPLOAD_RATE_LIMIT_PER_MINUTE` | `20` | Video upload requests per client IP per minute |
| `VERITY_REMOTE_GPU_WORKER_URL` | `None` | Optional remote/Colab GPU worker URL |
| `VERITY_REMOTE_GPU_API_KEY` | `None` | Optional Bearer token for remote GPU |

Frontend environment variables:
- `NEXT_PUBLIC_API_BASE` (default: `http://127.0.0.1:8000`)
- `NEXT_PUBLIC_API_KEY` (optional; sent as `X-API-Key` and WebSocket `api_key` query param when `VERITY_API_KEY` is enabled)

---

## 5. API Reference

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Service status, version, auth/rate-limit & remote GPU flags (public) |
| `POST /api/videos/upload` | Multipart upload (`file`, `mode=local\|hybrid_gpu`) → metadata + 3 frames + queued job |
| `GET /api/videos` | List ingested videos (newest first) |
| `GET /api/videos/{video_id}` | Get video metadata & thumbnails |
| `GET /api/videos/{video_id}/thumbnails/{filename}` | Serve extracted JPEG frame |
| `GET /api/videos/{video_id}/stream` | Stream uploaded video for playback |
| `DELETE /api/videos/{video_id}` | Delete video, jobs, and stored files |
| `POST /api/jobs` | Re-run analysis for an existing `video_id` |
| `GET /api/jobs/{job_id}` | Get job status, progress, preliminary & final reports |
| `GET /api/jobs/video/{video_id}` | List jobs for a video |
| `POST /api/jobs/{job_id}/cancel` | Cancel a queued/running job |
| `WS /api/jobs/{job_id}/ws` | Real-time job progress WebSocket stream |
| `GET /api/jobs/{job_id}/export/json` | Download forensic report JSON |
| `GET /api/jobs/{job_id}/export/html` | Printable HTML forensic report (save as PDF via browser print) |

---

## 6. Testing & Accuracy Evaluation

### Run Backend Test Suite
All tests use an isolated temporary SQLite database via [conftest.py](backend/tests/conftest.py) and never touch `backend/data/verityai.db`.

```bash
cd backend
pytest -v
```

### Evaluate Accuracy on Labelled Datasets
Evaluate detection accuracy (TP, FP, TN, FN, Precision, Recall, FPR, Miss Rate, F1, ROC-AUC) on FaceForensics++, Celeb-DF, GenVideo, or your own labelled dataset:

```bash
cd backend
# Directory layout: dataset/real/*.mp4 and dataset/fake/*.mp4
python scripts/evaluate_accuracy.py --dataset /path/to/dataset --engine face_deepfake --threshold 0.5 --out-md eval_results.md

# Or CSV manifest with columns: path,label
python scripts/evaluate_accuracy.py --manifest labels.csv --engine ai_generated --threshold 0.5 --out-json eval_aigen.json
```

See [docs/evaluation-report.md](docs/evaluation-report.md) for current synthetic sanity-check results and dataset guidance.

### Verify Frontend Build & Types
```bash
cd frontend
npm run build
```

---

## 7. License

Released under the [MIT License](LICENSE).
