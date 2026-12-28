export const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";
export const API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";

function authHeaders(extra?: HeadersInit): HeadersInit {
  const headers: Record<string, string> = {};
  if (API_KEY) {
    headers["X-API-Key"] = API_KEY;
  }
  if (extra) {
    Object.assign(headers, extra);
  }
  return headers;
}

export interface VideoRecord {
  id: string;
  original_filename: string;
  sha256_hash: string;
  file_size_bytes: number;
  container_format: string | null;
  video_codec: string | null;
  audio_codec: string | null;
  duration_seconds: number | null;
  fps: number | null;
  width: number | null;
  height: number | null;
  frame_count: number | null;
  bit_rate: number | null;
  raw_metadata: Record<string, unknown>;
  thumbnails: string[];
  created_at: string;
}

export interface EvidenceItem {
  category: string;
  start_sec: number;
  end_sec: number;
  severity: "info" | "low" | "medium" | "high";
  confidence: number | null;
  description: string;
  details: Record<string, unknown>;
}

export interface EngineResult {
  engine_name: string;
  engine_version: string;
  category: string;
  status: "completed" | "skipped" | "inconclusive" | "failed";
  score: number | null;
  summary: string;
  limitations: string[];
  evidence: EvidenceItem[];
  execution_ms: number;
}

export interface TimelineMarker {
  id: string;
  engine_name: string;
  category: string;
  start_sec: number;
  end_sec: number;
  severity: "info" | "low" | "medium" | "high";
  confidence: number | null;
  description: string;
}

export interface CategorySummary {
  verdict: string;
  max_score: number | null;
  evidence_count: number;
  engines: string[];
}

export interface AnalysisReport {
  pipeline_phase: string;
  mode: string;
  remote_gpu_configured: boolean;
  sampling_stats?: {
    sampled_frames: number;
    total_decoded_frames: number;
  };
  overall_assessment: string;
  category_summaries?: Record<string, CategorySummary>;
  timeline_markers?: TimelineMarker[];
  engines: EngineResult[];
}

export interface AnalysisJob {
  id: string;
  video_id: string;
  status: string;
  mode: string;
  stage: string;
  progress: number;
  error_message: string | null;
  preliminary_result: AnalysisReport | null;
  final_result: AnalysisReport | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface UploadResponse {
  video: VideoRecord;
  job: AnalysisJob;
}

export async function listVideos(): Promise<VideoRecord[]> {
  const res = await fetch(`${API_BASE}/api/videos`, { cache: "no-store", headers: authHeaders() });
  if (!res.ok) throw new Error(`Failed to load videos (${res.status})`);
  return res.json();
}

export async function listJobsForVideo(videoId: string): Promise<AnalysisJob[]> {
  const res = await fetch(`${API_BASE}/api/jobs/video/${videoId}`, {
    cache: "no-store",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(`Failed to load jobs (${res.status})`);
  return res.json();
}

export async function uploadVideo(file: File, mode: "local" | "hybrid_gpu"): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", mode);

  const res = await fetch(`${API_BASE}/api/videos/upload`, {
    method: "POST",
    body: form,
    headers: authHeaders(),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function deleteVideo(videoId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/videos/${videoId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(`Delete failed (${res.status})`);
}

export async function cancelJob(jobId: string): Promise<AnalysisJob> {
  const res = await fetch(`${API_BASE}/api/jobs/${jobId}/cancel`, {
    method: "POST",
    headers: authHeaders(),
  });
  if (!res.ok) throw new Error(`Cancel failed (${res.status})`);
  return res.json();
}

export function jobWsUrl(jobId: string): string {
  const base = API_BASE.replace(/^http/, "ws") + `/api/jobs/${jobId}/ws`;
  return API_KEY ? `${base}?api_key=${encodeURIComponent(API_KEY)}` : base;
}

export function jobExportJsonUrl(jobId: string): string {
  return `${API_BASE}/api/jobs/${jobId}/export/json`;
}

export function jobExportHtmlUrl(jobId: string): string {
  return `${API_BASE}/api/jobs/${jobId}/export/html`;
}

export function videoStreamUrl(videoId: string): string {
  return `${API_BASE}/api/videos/${videoId}/stream`;
}

export async function fetchHealth(): Promise<{
  status: string;
  remote_gpu_configured: boolean;
  auth_enabled?: boolean;
  rate_limit_enabled?: boolean;
}> {
  const res = await fetch(`${API_BASE}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function rerunJob(videoId: string, mode: "local" | "hybrid_gpu"): Promise<AnalysisJob> {
  const res = await fetch(`${API_BASE}/api/jobs`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ video_id: videoId, mode }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Failed to start job");
  }
  return res.json();
}
