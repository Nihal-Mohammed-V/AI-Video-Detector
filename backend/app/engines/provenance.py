"""Stage 2 Provenance (C2PA Assertion Parser) & Container Metadata Forensics Engine."""

from pathlib import Path
import re
import time
from typing import Any

from app.engines.base import DetectionEngine, EngineResult, EvidenceItem

_EDITING_SOFTWARE_HINTS = (
    "adobe",
    "premiere",
    "after effects",
    "davinci",
    "resolve",
    "capcut",
    "final cut",
    "handbrake",
    "lavf",
    "ffmpeg",
)

_C2PA_AI_ASSERTIONS = (
    b"trainedAlgorithmicMedia",
    b"compositeWithTrainedAlgorithmicMedia",
    b"algorithmicMedia",
)
_C2PA_CAPTURE_ASSERTIONS = (
    b"digitalCapture",
    b"virtualRecording",
)
_C2PA_GENERATORS = (
    "Google",
    "Veo",
    "Gemini",
    "Imagen",
    "SynthID",
    "OpenAI",
    "Sora",
    "Adobe",
    "Runway",
    "Midjourney",
    "Luma",
)


def _inspect_c2pa_jumbf(video_path: Path, max_scan_bytes: int = 16 * 1024 * 1024) -> dict[str, Any]:
    """Scan container header/tail bytes for C2PA JUMBF boxes and readable assertion tags."""
    size = video_path.stat().st_size
    markers = (b"c2pa", b"jumb", b"c2ma", b"c2cl")

    with video_path.open("rb") as f:
        head = f.read(min(size, max_scan_bytes))
        tail = b""
        if size > max_scan_bytes:
            f.seek(max(0, size - max_scan_bytes))
            tail = f.read(max_scan_bytes)

    blob = head + tail
    detected = any(m in blob for m in markers)
    if not detected:
        return {"detected": False, "ai_assertions": [], "capture_assertions": [], "generators": [], "actions": []}

    ai_hits = [m.decode("ascii") for m in _C2PA_AI_ASSERTIONS if m in blob]
    cap_hits = [m.decode("ascii") for m in _C2PA_CAPTURE_ASSERTIONS if m in blob]

    # Extract readable ASCII tokens around C2PA assertions (e.g., c2pa.actions, generator names)
    actions = sorted(set(re.findall(rb"c2pa\.[a-zA-Z0-9_.-]{2,32}", blob)))
    action_strs = [a.decode("ascii", errors="ignore") for a in actions[:12]]

    gen_hits = [g for g in _C2PA_GENERATORS if g.encode("ascii") in blob]

    return {
        "detected": True,
        "ai_assertions": ai_hits,
        "capture_assertions": cap_hits,
        "generators": gen_hits,
        "actions": action_strs,
    }


class ProvenanceEngine(DetectionEngine):
    """Inspects container metadata tags and parses C2PA JUMBF assertions."""

    name = "provenance_metadata_v1"
    version = "1.1.0"
    category = "provenance"

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        path = Path(video_path)
        raw_meta: dict[str, Any] = context.get("raw_metadata", {})

        container_tags = raw_meta.get("container_tags", {}) or {}
        video_tags = (raw_meta.get("video_stream") or {}).get("tags", {}) or {}
        all_tags = {**container_tags, **video_tags}

        c2pa_info = _inspect_c2pa_jumbf(path) if path.exists() else {"detected": False}
        evidence: list[EvidenceItem] = []
        score = 0.1

        if c2pa_info["detected"]:
            ai_assertions: list[str] = c2pa_info.get("ai_assertions", [])
            generators: list[str] = c2pa_info.get("generators", [])
            actions: list[str] = c2pa_info.get("actions", [])

            if ai_assertions:
                score = 0.95
                gen_text = f" (issuer/generator hints: {', '.join(generators)})" if generators else ""
                evidence.append(
                    EvidenceItem(
                        category="provenance",
                        start_sec=0.0,
                        end_sec=0.0,
                        severity="high",
                        confidence=0.98,
                        description=(
                            f"C2PA Content Credentials explicitly declare AI-generated/algorithmic media: "
                            f"{', '.join(ai_assertions)}{gen_text}."
                        ),
                        details=c2pa_info,
                    )
                )
            else:
                score = 0.0
                evidence.append(
                    EvidenceItem(
                        category="provenance",
                        start_sec=0.0,
                        end_sec=0.0,
                        severity="info",
                        confidence=0.85,
                        description=(
                            "C2PA/JUMBF provenance marker detected"
                            + (f" (actions: {', '.join(actions[:5])})" if actions else "")
                            + (f" [generator hints: {', '.join(generators)}]" if generators else "")
                            + "."
                        ),
                        details=c2pa_info,
                    )
                )
        else:
            evidence.append(
                EvidenceItem(
                    category="provenance",
                    start_sec=0.0,
                    end_sec=0.0,
                    severity="info",
                    confidence=None,
                    description="No C2PA Content Credentials manifest found (common for most videos; not evidence of fakery).",
                    details={"c2pa_marker_detected": False},
                )
            )

        encoder_hits: list[str] = []
        for k, v in all_tags.items():
            val_str = str(v)
            low = val_str.lower()
            if any(hint in low for hint in _EDITING_SOFTWARE_HINTS):
                encoder_hits.append(f"{k}={val_str}")

        if encoder_hits:
            evidence.append(
                EvidenceItem(
                    category="provenance",
                    start_sec=0.0,
                    end_sec=0.0,
                    severity="low",
                    confidence=0.8,
                    description=f"Container tags indicate encoding/editing software: {', '.join(encoder_hits[:4])}.",
                    details={"encoder_tags": encoder_hits},
                )
            )

        if c2pa_info.get("ai_assertions"):
            summary = f"C2PA AI-generated assertion detected ({', '.join(c2pa_info['ai_assertions'])})."
        elif c2pa_info["detected"]:
            summary = "C2PA manifest detected. " + (
                f"Found {len(encoder_hits)} encoder tag(s)." if encoder_hits else "No editing-software tags found."
            )
        else:
            summary = "No C2PA manifest found. " + (
                f"Detected {len(encoder_hits)} encoder/software metadata tag(s)."
                if encoder_hits
                else "No editing-software tags found in container headers."
            )

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status="completed",
            score=round(score, 3),
            summary=summary,
            limitations=[
                "Absence of C2PA credentials does not imply manipulation.",
                "Cryptographic signature chain verification requires an external C2PA trust-list verifier.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
