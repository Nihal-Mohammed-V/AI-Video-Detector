# VerityAI

Local-first, multi-engine video forensics platform for technical investigators, built with **FastAPI**, **Next.js**, **PyAV**, **OpenCV**, **MediaPipe**, and **ONNX Runtime**.

---

## 1. Architecture Overview (Phases 1–7)

### Stage 1: Fast Screening
- **Ingest & Metadata** ([storage.py](backend/app/services/storage.py), [media.py](backend/app/services/media.py)): Streams uploads safely, computes SHA-256 digest, extracts container/stream metadata via PyAV, and saves the first 3 frames as JPEG thumbnails.
- **Single-Pass Sampler** ([sampler.py](backend/app/services/sampler.py)): Decodes up to 24 evenly spaced frames (max 640px width) while checking presentation timestamps (PTS) for non-monotonic jumps or gaps.
- **`tampering_screening_v1`** ([tampering.py](backend/app/engines/tampering.py)): 64-bit dHash duplicate-frame check, grayscale histogram + L1 abrupt scene-cut detection, and PTS irregularity reporting.
- **`mirroring_screening_v1`** ([mirroring.py](backend/app/engines/mirroring.py)): Horizontal symmetry correlation check.
- **`face_presence_v1`** ([face_presence.py](backend/app/engines/face_presence.py)): MediaPipe Tasks BlazeFace detector (auto-falls back to OpenCV Haar Cascade if `.tflite` is unavailable).

### Stage 2: Bounded Parallel Deep Analysis
- **`face_deepfake_onnx_v1`** ([face_deepfake.py](backend/app/engines/face_deepfake.py), [face_tracker.py](backend/app/services/face_tracker.py)): IOU face tracking + batched ONNX Runtime inference (`backend/models/face_deepfake.onnx`) or Mode B remote GPU hook.
- **`ai_gen_detector_v1`** ([ai_generated.py](backend/app/engines/ai_generated.py)): 2D FFT spectral peakiness + temporal high-pass shimmer heuristics, fused with optional ONNX classifier (`backend/models/ai_gen_classifier.onnx`) or Mode B remote GPU hook.
- **`cam_recording_v1`** ([cam_recording.py](backend/app/engines/cam_recording.py)): Mid-band moiré grid FFT spike detection, alternating brightness flicker, and blackout-frame detection.
- **`audio_visual_sync_v1`** ([audio_visual.py](backend/app/engines/audio_visual.py)): Audio/video stream duration drift and RMS energy check via PyAV.
- **`provenance_metadata_v1`** ([provenance.py](backend/app/engines/provenance.py)): C2PA/JUMBF marker byte scan and editing/encoding software tag inspection.

### Aggregation & Reporting
- **Aggregator** ([aggregator.py](backend/app/services/aggregator.py)): Produces `category_summaries` and sorted `timeline_markers`.
- **Exports** ([jobs.py](backend/app/api/jobs.py)): Downloadable JSON (`/api/jobs/{job_id}/export/json`) and printable HTML/PDF (`/api/jobs/{job_id}/export/html`).

---

## 2. Running Locally (Windows PowerShell)

### Terminal 1 — Start FastAPI Backend
```powershell
cd C:\Users\nihal\.gemini\antigravity\scratch\verityai\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### Terminal 2 — Start Next.js Frontend
```powershell
cd C:\Users\nihal\.gemini\antigravity\scratch\verityai\frontend
npm run dev
```
- Open `http://localhost:3000` in your browser.
- For production build:
  ```powershell
  npm run build
  npm run start
  ```

---

## 3. Configuration & Mode B (Remote / Colab GPU Hook)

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
| `VERITY_REMOTE_GPU_WORKER_URL` | `None` | Optional remote/Colab GPU worker URL |
| `VERITY_REMOTE_GPU_API_KEY` | `None` | Optional Bearer token for remote GPU |

Frontend environment variable:
- `NEXT_PUBLIC_API_BASE` (default: `http://127.0.0.1:8000`)

### Optional ONNX Model Weights
Place exported ONNX models in `backend/models/`:
- `backend/models/face_deepfake.onnx` — Face manipulation classifier (`[N, 3, H, W]` or `[N, H, W, 3]`).
- `backend/models/ai_gen_classifier.onnx` — Synthetic video frame classifier (`[N, 3, H, W]` or `[N, H, W, 3]`).

If absent, Stage 2 still runs all heuristic/forensic engines and reports `inconclusive` (for face deepfake) or heuristic-only results (for AI-gen) with explicit limitations.

---

## 4. API Reference

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Service status, version, remote GPU status |
| `POST /api/videos/upload` | Multipart upload (`file`, `mode=local\|hybrid_gpu`) -> metadata + 3 frames + queued job |
| `GET /api/videos` | List ingested videos (newest first) |
| `GET /api/videos/{video_id}` | Get video metadata & thumbnails |
| `GET /api/videos/{video_id}/thumbnails/{filename}` | Serve extracted JPEG frame |
| `DELETE /api/videos/{video_id}` | Delete video, jobs, and stored files |
| `POST /api/jobs` | Re-run analysis for an existing `video_id` |
| `GET /api/jobs/{job_id}` | Get job status, progress, preliminary & final reports |
| `GET /api/jobs/video/{video_id}` | List jobs for a video |
| `POST /api/jobs/{job_id}/cancel` | Cancel a queued/running job |
| `WS /api/jobs/{job_id}/ws` | Real-time job progress WebSocket stream |
| `GET /api/jobs/{job_id}/export/json` | Download forensic report JSON |
| `GET /api/jobs/{job_id}/export/html` | Printable HTML forensic report (save as PDF via browser print) |

---

## 5. Testing

### Run Full Backend Test Suite (Phases 1–7)
```powershell
cd C:\Users\nihal\.gemini\antigravity\scratch\verityai\backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Run Individual Phase Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_phase1.py -v  # Upload, PyAV metadata, 3 thumbnails
.\.venv\Scripts\python.exe -m pytest tests/test_phase2.py -v  # Stage 1 tampering, mirroring, face presence
.\.venv\Scripts\python.exe -m pytest tests/test_phase3.py -v  # IOU face tracking & ONNX batch inference
.\.venv\Scripts\python.exe -m pytest tests/test_phase4.py -v  # AI-gen spectral + ONNX interval detection
.\.venv\Scripts\python.exe -m pytest tests/test_phase5.py -v  # CamRip, Audio-Visual, Provenance/C2PA
.\.venv\Scripts\python.exe -m pytest tests/test_phase6.py -v  # Aggregator, timeline markers, JSON/HTML export
.\.venv\Scripts\python.exe -m pytest tests/test_phase7.py -v  # Security headers, UUID validation, ONNX cache
```

### Verify Frontend Build & Types
```powershell
cd C:\Users\nihal\.gemini\antigravity\scratch\verityai\frontend
npm run build
```
