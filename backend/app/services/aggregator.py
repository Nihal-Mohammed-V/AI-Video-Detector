"""Evidence aggregation and interactive timeline builder for VerityAI reports."""

from typing import Any

from app.engines.base import EngineResult


def build_aggregated_report(
    *,
    phase: str,
    mode: str,
    remote_gpu_configured: bool,
    video_snapshot: dict[str, Any],
    sampled_count: int,
    total_decoded: int,
    results: list[EngineResult],
    stage_label: str,
) -> dict[str, Any]:
    """Combine engine outputs into sectioned category summaries and timeline markers."""
    timeline_markers: list[dict[str, Any]] = []
    category_buckets: dict[str, list[EngineResult]] = {}

    for r in results:
        category_buckets.setdefault(r.category, []).append(r)
        for idx, ev in enumerate(r.evidence):
            timeline_markers.append(
                {
                    "id": f"{r.engine_name}-{idx}",
                    "engine_name": r.engine_name,
                    "category": ev.category,
                    "start_sec": ev.start_sec,
                    "end_sec": ev.end_sec,
                    "severity": ev.severity,
                    "confidence": ev.confidence,
                    "description": ev.description,
                }
            )

    timeline_markers.sort(key=lambda m: (m["start_sec"], m["end_sec"]))

    category_summaries: dict[str, dict[str, Any]] = {}
    for cat, eng_list in category_buckets.items():
        all_ev = [ev for e in eng_list for ev in e.evidence]
        high_or_med = [ev for ev in all_ev if ev.severity in ("medium", "high")]
        low_ev = [ev for ev in all_ev if ev.severity == "low"]
        scores = [e.score for e in eng_list if e.score is not None]
        statuses = {e.status for e in eng_list}
        engine_names = {e.engine_name for e in eng_list}
        has_inconclusive_or_failed = bool(statuses & {"inconclusive", "failed"})
        only_face_presence = cat == "face_manipulation" and engine_names == {"face_presence_v1"}

        if high_or_med:
            verdict = "suspicious"
        elif low_ev:
            verdict = "review"
        elif has_inconclusive_or_failed or only_face_presence:
            verdict = "inconclusive"
        elif statuses == {"skipped"}:
            verdict = "skipped"
        elif "completed" not in statuses:
            verdict = "inconclusive"
        else:
            verdict = "clean"

        category_summaries[cat] = {
            "verdict": verdict,
            "max_score": round(max(scores), 3) if scores else None,
            "evidence_count": len(all_ev),
            "engines": [e.engine_name for e in eng_list],
        }

    flagged_med_high = [m for m in timeline_markers if m["severity"] in ("medium", "high")]
    flagged_low = [m for m in timeline_markers if m["severity"] == "low"]
    inconclusive_cats = [cat for cat, s in category_summaries.items() if s["verdict"] == "inconclusive"]
    if flagged_med_high:
        overall = (
            f"{stage_label} flagged {len(flagged_med_high)} medium/high-severity cue(s) across "
            f"{len({m['category'] for m in flagged_med_high})} category(ies). Inspect timeline markers before drawing conclusions."
        )
    elif flagged_low:
        overall = (
            f"No high-severity anomalies in {stage_label}; {len(flagged_low)} minor/low-severity cue(s) noted for review."
        )
    elif inconclusive_cats:
        overall = (
            f"No strong manipulation cues detected in completed checks during {stage_label}, "
            f"but {len(inconclusive_cats)} category(ies) were inconclusive ({', '.join(sorted(inconclusive_cats))})."
        )
    else:
        overall = f"{stage_label} found no strong manipulation cues across sampled frames."

    return {
        "pipeline_phase": phase,
        "mode": mode,
        "remote_gpu_configured": remote_gpu_configured,
        "sampling_stats": {
            "sampled_frames": sampled_count,
            "total_decoded_frames": total_decoded,
        },
        "overall_assessment": overall,
        "category_summaries": category_summaries,
        "timeline_markers": timeline_markers,
        "metadata_summary": {
            "sha256": video_snapshot["sha256"],
            "container": video_snapshot["container_format"],
            "video_codec": video_snapshot["video_codec"],
            "audio_codec": video_snapshot["audio_codec"],
            "resolution": f"{video_snapshot['width']}x{video_snapshot['height']}"
            if video_snapshot["width"] and video_snapshot["height"]
            else None,
            "fps": video_snapshot["fps"],
            "duration_seconds": video_snapshot["duration_seconds"],
        },
        "thumbnails": video_snapshot["thumbnails"],
        "engines": [r.model_dump() for r in results],
    }
