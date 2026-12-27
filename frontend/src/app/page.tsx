"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Cpu,
  FileVideo,
  Film,
  HardDrive,
  Loader2,
  ShieldAlert,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import {
  API_BASE,
  AnalysisJob,
  VideoRecord,
  cancelJob,
  deleteVideo,
  fetchHealth,
  jobExportHtmlUrl,
  jobExportJsonUrl,
  jobWsUrl,
  listJobsForVideo,
  listVideos,
  rerunJob,
  uploadVideo,
  videoStreamUrl,
  TimelineMarker,
} from "@/lib/api";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

export default function VerityWorkbench() {
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [selectedVideo, setSelectedVideo] = useState<VideoRecord | null>(null);
  const [activeJob, setActiveJob] = useState<AnalysisJob | null>(null);
  const [mode, setMode] = useState<"local" | "hybrid_gpu">("local");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showRawMeta, setShowRawMeta] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState<string>("all");
  const [selectedMarker, setSelectedMarker] = useState<TimelineMarker | null>(null);
  const [remoteGpuReady, setRemoteGpuReady] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const refreshVideos = useCallback(async () => {
    try {
      const [items, health] = await Promise.all([listVideos(), fetchHealth().catch(() => null)]);
      setVideos(items);
      if (health) setRemoteGpuReady(health.remote_gpu_configured);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to connect to backend");
    }
  }, []);

  useEffect(() => {
    refreshVideos();
    return () => {
      wsRef.current?.close();
    };
  }, [refreshVideos]);

  const subscribeToJob = useCallback((job: AnalysisJob) => {
    setActiveJob(job);
    wsRef.current?.close();

    if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
      return;
    }

    const ws = new WebSocket(jobWsUrl(job.id));
    wsRef.current = ws;

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setActiveJob((prev) =>
        prev
          ? {
            ...prev,
            status: data.status,
            stage: data.stage,
            progress: data.progress,
            preliminary_result: data.preliminary_result,
            final_result: data.final_result,
            error_message: data.error_message,
          }
          : prev
      );
      if (["completed", "failed", "cancelled"].includes(data.status)) {
        ws.close();
      }
    };
  }, []);

  const handleSelectVideo = async (video: VideoRecord) => {
    setSelectedVideo(video);
    setError(null);
    try {
      const jobs = await listJobsForVideo(video.id);
      if (jobs.length > 0) {
        subscribeToJob(jobs[0]);
      } else {
        setActiveJob(null);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load job");
    }
  };

  const handleFileUpload = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    setUploading(true);
    try {
      const res = await uploadVideo(file, mode);
      setSelectedVideo(res.video);
      setVideos((prev) => [res.video, ...prev]);
      subscribeToJob(res.job);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (videoId: string) => {
    try {
      await deleteVideo(videoId);
      setVideos((prev) => prev.filter((v) => v.id !== videoId));
      if (selectedVideo?.id === videoId) {
        setSelectedVideo(null);
        setActiveJob(null);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed");
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    const updated = await cancelJob(activeJob.id);
    setActiveJob(updated);
  };

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-[#0d1322]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
              <ShieldAlert className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">VerityAI</h1>
              <p className="text-xs text-slate-400">
                Local-First Multi-Engine Video Forensics Workbench
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span
              className={`rounded-full border px-3 py-1 font-mono text-xs ${
                remoteGpuReady
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-slate-700 bg-slate-800/70 text-slate-400"
              }`}
            >
              Remote GPU: {remoteGpuReady ? "Connected" : "Off"}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-800/70 px-3 py-1 font-mono text-xs text-slate-300">
              API: {API_BASE}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-6 lg:grid-cols-12">
        {/* Left column: Upload & Case History */}
        <section className="space-y-6 lg:col-span-4">
          <div className="rounded-xl border border-slate-800 bg-[#0f1628] p-5">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-slate-300">
              <Upload className="h-4 w-4 text-cyan-400" />
              Ingest Evidence Video
            </h2>

            <div className="mb-4 grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setMode("local")}
                className={`flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${mode === "local"
                  ? "border-cyan-500/60 bg-cyan-500/15 text-cyan-300"
                  : "border-slate-700 bg-slate-900/60 text-slate-400 hover:text-slate-200"
                  }`}
              >
                <HardDrive className="h-3.5 w-3.5" />
                Local Mode
              </button>
              <button
                type="button"
                onClick={() => setMode("hybrid_gpu")}
                className={`flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${mode === "hybrid_gpu"
                  ? "border-cyan-500/60 bg-cyan-500/15 text-cyan-300"
                  : "border-slate-700 bg-slate-900/60 text-slate-400 hover:text-slate-200"
                  }`}
              >
                <Cpu className="h-3.5 w-3.5" />
                Hybrid GPU Hook
              </button>
            </div>

            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-900/50 px-4 py-8 text-center transition hover:border-cyan-500/60 hover:bg-slate-900">
              {uploading ? (
                <Loader2 className="mb-2 h-8 w-8 animate-spin text-cyan-400" />
              ) : (
                <FileVideo className="mb-2 h-8 w-8 text-slate-400" />
              )}
              <span className="text-sm font-medium text-slate-200">
                {uploading ? "Uploading & extracting frames..." : "Select MP4, MOV, WebM, MKV, or AVI"}
              </span>
              <span className="mt-1 text-xs text-slate-500">Max 500 MB · Up to 5 min</span>
              <input
                type="file"
                accept=".mp4,.mov,.webm,.mkv,.avi"
                className="hidden"
                disabled={uploading}
                onChange={(e) => handleFileUpload(e.target.files?.[0])}
              />
            </label>

            {error && (
              <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
                {error}
              </div>
            )}
          </div>

          {/* Case History */}
          <div className="rounded-xl border border-slate-800 bg-[#0f1628] p-5">
            <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-300">
              Ingested Cases ({videos.length})
            </h2>
            {videos.length === 0 ? (
              <p className="text-xs text-slate-500">No videos ingested yet.</p>
            ) : (
              <ul className="space-y-2">
                {videos.map((v) => {
                  const active = selectedVideo?.id === v.id;
                  return (
                    <li
                      key={v.id}
                      className={`flex items-center justify-between rounded-lg border p-3 transition ${active
                        ? "border-cyan-500/50 bg-cyan-500/10"
                        : "border-slate-800 bg-slate-900/50 hover:border-slate-700"
                        }`}
                    >
                      <button
                        type="button"
                        onClick={() => handleSelectVideo(v)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <p className="truncate text-sm font-medium text-slate-100">
                          {v.original_filename}
                        </p>
                        <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                          {v.width ?? "?"}x{v.height ?? "?"} · {v.duration_seconds ?? "?"}s ·{" "}
                          {formatBytes(v.file_size_bytes)}
                        </p>
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDelete(v.id)}
                        title="Delete case"
                        className="ml-2 rounded p-1.5 text-slate-500 hover:bg-rose-500/15 hover:text-rose-400"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </section>

        {/* Right column: Inspection & Job Progress */}
        <section className="space-y-6 lg:col-span-8">
          {!selectedVideo ? (
            <div className="flex min-h-[420px] flex-col items-center justify-center rounded-xl border border-slate-800 bg-[#0f1628] p-8 text-center">
              <Film className="mb-3 h-10 w-10 text-slate-600" />
              <h3 className="text-base font-medium text-slate-300">No Evidence Selected</h3>
              <p className="mt-1 max-w-md text-xs text-slate-500">
                Upload a video or select an ingested case to inspect container metadata, SHA-256
                integrity hash, and initial decoded frames.
              </p>
            </div>
          ) : (
            <>
              {/* Job Status Card */}
              {activeJob && (
                <div className="rounded-xl border border-slate-800 bg-[#0f1628] p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {activeJob.status === "completed" ? (
                        <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                      ) : activeJob.status === "failed" || activeJob.status === "cancelled" ? (
                        <XCircle className="h-5 w-5 text-rose-400" />
                      ) : (
                        <Activity className="h-5 w-5 animate-pulse text-cyan-400" />
                      )}
                      <div>
                        <p className="text-sm font-semibold text-white">
                          Job Status: <span className="uppercase">{activeJob.status}</span>
                        </p>
                        <p className="font-mono text-xs text-slate-400">
                          Stage: {activeJob.stage} · Mode: {activeJob.mode}
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={async () => {
                          if (!selectedVideo) return;
                          try {
                            const nextJob = await rerunJob(selectedVideo.id, mode);
                            subscribeToJob(nextJob);
                          } catch (e) {
                            setError(e instanceof Error ? e.message : "Re-run failed");
                          }
                        }}
                        className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20"
                      >
                        Re-run ({mode})
                      </button>
                      {["queued", "running"].includes(activeJob.status) && (
                        <button
                          type="button"
                          onClick={handleCancel}
                          className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20"
                        >
                          Cancel Job
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full bg-cyan-400 transition-all duration-300"
                      style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
                    />
                  </div>

                  {activeJob.error_message && (
                    <p className="mt-3 text-xs text-rose-300">{activeJob.error_message}</p>
                  )}
                </div>
              )}

              {/* Stage 1 + 2 Forensic Findings, Interactive Timeline & Export */}
              {(activeJob?.final_result || activeJob?.preliminary_result) && (() => {
                const report = activeJob.final_result || activeJob.preliminary_result!;
                const duration = Math.max(selectedVideo.duration_seconds || 1, 0.1);
                const markers = report.timeline_markers || [];
                const categories = report.category_summaries ? Object.entries(report.category_summaries) : [];
                const visibleEngines =
                  selectedCategory === "all"
                    ? report.engines
                    : report.engines.filter((e) => e.category === selectedCategory);

                return (
                  <div className="rounded-xl border border-slate-800 bg-[#0f1628] p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                        {activeJob.final_result
                          ? "Forensic Report & Evidence Timeline"
                          : "Stage 1 Preliminary Findings (Stage 2 Running...)"}
                      </h2>
                      <div className="flex flex-wrap items-center gap-2">
                        {report.sampling_stats && (
                          <span className="font-mono text-xs text-slate-400">
                            Sampled {report.sampling_stats.sampled_frames} /{" "}
                            {report.sampling_stats.total_decoded_frames} frames
                          </span>
                        )}
                        <a
                          href={jobExportJsonUrl(activeJob.id)}
                          target="_blank"
                          rel="noreferrer"
                          className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-cyan-500/60"
                        >
                          Export JSON
                        </a>
                        <a
                          href={jobExportHtmlUrl(activeJob.id)}
                          target="_blank"
                          rel="noreferrer"
                          className="rounded border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-xs text-cyan-200 hover:bg-cyan-500/25"
                        >
                          Printable Report (PDF)
                        </a>
                      </div>
                    </div>

                    <div className="mb-4 rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-3 text-xs text-cyan-100">
                      {report.overall_assessment}
                    </div>

                    {/* Interactive Evidence Player & Timeline */}
                    <div className="mb-4 overflow-hidden rounded-lg border border-slate-800 bg-black">
                      <video
                        ref={videoRef}
                        key={selectedVideo.id}
                        src={videoStreamUrl(selectedVideo.id)}
                        controls
                        className="max-h-72 w-full object-contain"
                      />
                    </div>

                    <div className="mb-4 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                      <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                        <span className="uppercase tracking-wider">Interactive Evidence Timeline</span>
                        <span className="font-mono">0.00s — {duration.toFixed(2)}s</span>
                      </div>
                      <div className="relative h-7 w-full rounded bg-slate-900">
                        {markers.map((m) => {
                          const leftPct = Math.min(98, Math.max(0, (m.start_sec / duration) * 100));
                          const widthPct = Math.max(
                            1.5,
                            Math.min(100 - leftPct, ((m.end_sec - m.start_sec) / duration) * 100)
                          );
                          const color =
                            m.severity === "high"
                              ? "bg-rose-500"
                              : m.severity === "medium"
                                ? "bg-amber-400"
                                : m.severity === "low"
                                  ? "bg-yellow-300"
                                  : "bg-cyan-400/70";
                          return (
                            <button
                              key={m.id}
                              type="button"
                              onClick={() => {
                                setSelectedMarker(m);
                                if (videoRef.current) {
                                  videoRef.current.currentTime = m.start_sec;
                                }
                              }}
                              title={`${m.category} (${m.start_sec.toFixed(2)}s): ${m.description}`}
                              style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                              className={`absolute top-1 h-5 rounded-sm ${color} opacity-85 transition hover:opacity-100 focus:outline-none focus:ring-2 focus:ring-white`}
                            />
                          );
                        })}
                      </div>
                      {selectedMarker && (
                        <div className="mt-2 rounded border border-slate-800 bg-slate-900/90 p-2 text-xs">
                          <span className="font-mono text-cyan-300">
                            [{selectedMarker.start_sec.toFixed(2)}s–{selectedMarker.end_sec.toFixed(2)}s]
                          </span>{" "}
                          <span className="font-semibold uppercase text-slate-200">
                            {selectedMarker.category}
                          </span>{" "}
                          <span className="text-slate-300">— {selectedMarker.description}</span>
                        </div>
                      )}
                    </div>

                    {/* Category Filter Chips */}
                    {categories.length > 0 && (
                      <div className="mb-4 flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() => setSelectedCategory("all")}
                          className={`rounded-full border px-3 py-1 text-xs ${
                            selectedCategory === "all"
                              ? "border-cyan-500 bg-cyan-500/20 text-cyan-200"
                              : "border-slate-700 bg-slate-900 text-slate-400"
                          }`}
                        >
                          All ({report.engines.length})
                        </button>
                        {categories.map(([cat, info]) => (
                          <button
                            key={cat}
                            type="button"
                            onClick={() => setSelectedCategory(cat)}
                            className={`rounded-full border px-3 py-1 font-mono text-[11px] ${
                              selectedCategory === cat
                                ? "border-cyan-500 bg-cyan-500/20 text-cyan-200"
                                : "border-slate-700 bg-slate-900 text-slate-300"
                            }`}
                          >
                            {cat}: {info.verdict}
                          </button>
                        ))}
                      </div>
                    )}

                    <div className="space-y-3">
                      {visibleEngines.map((eng) => (
                        <div
                          key={eng.engine_name}
                          className="rounded-lg border border-slate-800 bg-slate-900/60 p-4"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="font-mono text-xs font-semibold text-white">
                                {eng.engine_name}
                              </span>
                              <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] uppercase text-slate-300">
                                {eng.category}
                              </span>
                            </div>
                            <div className="flex items-center gap-3 font-mono text-xs text-slate-400">
                              {eng.score !== null && (
                                <span>Score (uncalibrated): {eng.score.toFixed(2)}</span>
                              )}
                              <span>{eng.execution_ms} ms</span>
                            </div>
                          </div>

                          <p className="mt-2 text-xs text-slate-200">{eng.summary}</p>

                          {eng.evidence.length > 0 && (
                            <ul className="mt-3 space-y-1.5">
                              {eng.evidence.map((ev, idx) => (
                                <li
                                  key={idx}
                                  className="flex items-start justify-between gap-3 rounded border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs"
                                >
                                  <div>
                                    <span className="font-mono text-[11px] text-cyan-300">
                                      [{ev.start_sec.toFixed(2)}s
                                      {ev.end_sec !== ev.start_sec ? `–${ev.end_sec.toFixed(2)}s` : ""}]
                                    </span>{" "}
                                    <span className="text-slate-200">{ev.description}</span>
                                  </div>
                                  <span
                                    className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] uppercase ${ev.severity === "high"
                                      ? "bg-rose-500/20 text-rose-300"
                                      : ev.severity === "medium"
                                        ? "bg-amber-500/20 text-amber-300"
                                        : ev.severity === "low"
                                          ? "bg-yellow-500/15 text-yellow-200"
                                          : "bg-slate-800 text-slate-300"
                                      }`}
                                  >
                                    {ev.severity}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          )}

                          {eng.limitations.length > 0 && (
                            <p className="mt-2 text-[11px] text-slate-500">
                              Limitations: {eng.limitations.join(" ")}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}

              {/* First 3 Decoded Frames */}
              <div className="rounded-xl border border-slate-800 bg-[#0f1628] p-5">
                <h2 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-300">
                  Initial Decoded Frames (Phase 1 Preview)
                </h2>
                {selectedVideo.thumbnails.length === 0 ? (
                  <p className="text-xs text-slate-500">No frames extracted.</p>
                ) : (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                    {selectedVideo.thumbnails.map((thumb, idx) => (
                      <div
                        key={thumb}
                        className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950"
                      >
                        <img
                          src={`${API_BASE}${thumb}`}
                          alt={`Frame ${idx}`}
                          className="aspect-video w-full object-contain"
                        />
                        <div className="border-t border-slate-800 px-3 py-1.5 font-mono text-[11px] text-slate-400">
                          Frame #{idx}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Technical Forensic Metadata */}
              <div className="rounded-xl border border-slate-800 bg-[#0f1628] p-5">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                    Container & Stream Forensics
                  </h2>
                  <button
                    type="button"
                    onClick={() => setShowRawMeta((s) => !s)}
                    className="text-xs text-cyan-400 hover:underline"
                  >
                    {showRawMeta ? "Hide Raw JSON" : "Show Raw JSON"}
                  </button>
                </div>

                <dl className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                    <dt className="text-slate-500">Container</dt>
                    <dd className="mt-1 font-mono text-slate-200">
                      {selectedVideo.container_format ?? "—"}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                    <dt className="text-slate-500">Video / Audio Codec</dt>
                    <dd className="mt-1 font-mono text-slate-200">
                      {selectedVideo.video_codec ?? "—"} / {selectedVideo.audio_codec ?? "none"}
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                    <dt className="text-slate-500">Resolution & FPS</dt>
                    <dd className="mt-1 font-mono text-slate-200">
                      {selectedVideo.width ?? "?"}x{selectedVideo.height ?? "?"} @{" "}
                      {selectedVideo.fps ?? "?"} fps
                    </dd>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                    <dt className="text-slate-500">Duration / Frames</dt>
                    <dd className="mt-1 font-mono text-slate-200">
                      {selectedVideo.duration_seconds ?? "?"}s ({selectedVideo.frame_count ?? "?"})
                    </dd>
                  </div>
                </dl>

                <div className="mt-3 rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                  <p className="text-[11px] uppercase tracking-wider text-slate-500">SHA-256 Digest</p>
                  <p className="mt-1 break-all font-mono text-xs text-cyan-300">
                    {selectedVideo.sha256_hash}
                  </p>
                </div>

                {showRawMeta && (
                  <pre className="mt-3 max-h-64 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
                    {JSON.stringify(selectedVideo.raw_metadata, null, 2)}
                  </pre>
                )}
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  );
}
