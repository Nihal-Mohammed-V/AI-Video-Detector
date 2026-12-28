"""Stage 2 Provenance (Official C2PA SDK Verification) & Container Metadata Forensics Engine."""

import json
from pathlib import Path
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

_AI_SOURCE_TYPES = (
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
    "algorithmicMedia",
    "trainedAlgorithmicData",
)
_CAPTURE_SOURCE_TYPES = (
    "digitalCapture",
    "virtualRecording",
    "negativeFilm",
    "positiveFilm",
)

_RAW_MARKER_HINTS = (
    b"trainedAlgorithmicMedia",
    b"compositeWithTrainedAlgorithmicMedia",
    b"c2pa.actions",
)


def _has_raw_c2pa_text_hints(video_path: Path, max_scan_bytes: int = 8 * 1024 * 1024) -> bool:
    """Detect raw C2PA-like strings that failed real C2PA parsing (possible spoofing or corruption)."""
    try:
        size = video_path.stat().st_size
        with video_path.open("rb") as f:
            head = f.read(min(size, max_scan_bytes))
            tail = b""
            if size > max_scan_bytes:
                f.seek(max(0, size - max_scan_bytes))
                tail = f.read(max_scan_bytes)
        blob = head + tail
        return any(hint in blob for hint in _RAW_MARKER_HINTS)
    except OSError:
        return False


def _extract_assertions_info(manifest: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Extract AI digitalSourceType hits, capture hits, and action labels from a parsed C2PA manifest."""
    ai_hits: set[str] = set()
    capture_hits: set[str] = set()
    actions: set[str] = set()

    for assertion in manifest.get("assertions", []) or []:
        label = str(assertion.get("label", ""))
        data = assertion.get("data", {})
        if not isinstance(data, dict):
            continue
        if label.startswith("c2pa.actions"):
            for act in data.get("actions", []) or []:
                if not isinstance(act, dict):
                    continue
                if act.get("action"):
                    actions.add(str(act["action"]))
                dst = str(act.get("digitalSourceType", ""))
                if not dst:
                    continue
                dst_tail = dst.rsplit("/", 1)[-1]
                for ai_tok in _AI_SOURCE_TYPES:
                    if ai_tok.lower() == dst_tail.lower() or ai_tok.lower() in dst.lower():
                        ai_hits.add(ai_tok)
                for cap_tok in _CAPTURE_SOURCE_TYPES:
                    if cap_tok.lower() == dst_tail.lower() or cap_tok.lower() in dst.lower():
                        capture_hits.add(cap_tok)
        elif "digitalSourceType" in data:
            dst = str(data["digitalSourceType"])
            dst_tail = dst.rsplit("/", 1)[-1]
            for ai_tok in _AI_SOURCE_TYPES:
                if ai_tok.lower() == dst_tail.lower() or ai_tok.lower() in dst.lower():
                    ai_hits.add(ai_tok)

    return sorted(ai_hits), sorted(capture_hits), sorted(actions)


def _extract_claim_generators(manifest: dict[str, Any]) -> list[str]:
    generators: list[str] = []
    cg = manifest.get("claim_generator")
    if isinstance(cg, str) and cg:
        generators.append(cg)
    for info in manifest.get("claim_generator_info", []) or []:
        if isinstance(info, dict):
            name = info.get("name")
            if isinstance(name, str) and name and name not in generators:
                generators.append(name)
    return generators


def _verify_c2pa_with_sdk(video_path: Path) -> dict[str, Any]:
    """Parse and cryptographically validate C2PA manifests using the official c2pa-python SDK."""
    try:
        import c2pa
    except ImportError:
        return {"sdk_available": False, "detected": False, "error": "c2pa-python library not installed."}

    try:
        with c2pa.Reader(video_path) as reader:
            raw_json = reader.json()
            manifest_store = json.loads(raw_json) if raw_json else {}
            active = reader.get_active_manifest()
            if active is None and isinstance(manifest_store, dict):
                active_label = manifest_store.get("active_manifest")
                active = (manifest_store.get("manifests") or {}).get(active_label) if active_label else None
            if not isinstance(active, dict):
                return {"sdk_available": True, "detected": False, "error": None}

            val_state = reader.get_validation_state()
            val_state_str = str(val_state) if val_state is not None else "Unknown"
            val_status = manifest_store.get("validation_status", []) if isinstance(manifest_store, dict) else []
            val_results = None
            try:
                val_results = reader.get_validation_results()
            except Exception:
                val_results = None

            ai_hits, cap_hits, actions = _extract_assertions_info(active)
            generators = _extract_claim_generators(active)

            # Treat only explicit Valid / Trusted states as cryptographically verified.
            signature_valid = val_state_str.lower() in ("valid", "trusted")

            return {
                "sdk_available": True,
                "detected": True,
                "validation_state": val_state_str,
                "signature_valid": signature_valid,
                "validation_status": val_status,
                "validation_results": val_results,
                "ai_assertions": ai_hits,
                "capture_assertions": cap_hits,
                "actions": actions,
                "generators": generators,
                "title": active.get("title"),
                "error": None,
            }
    except Exception as exc:
        err_msg = str(exc)
        low = err_msg.lower()
        no_manifest = "manifestnotfound" in low or "no jumbf" in low or "no manifest" in low
        return {
            "sdk_available": True,
            "detected": False,
            "error": None if no_manifest else err_msg,
        }


class ProvenanceEngine(DetectionEngine):
    """Inspects container metadata tags and verifies C2PA manifests via the official c2pa library."""

    name = "provenance_metadata_v1"
    version = "2.0.0"
    category = "provenance"

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        path = Path(video_path)
        raw_meta: dict[str, Any] = context.get("raw_metadata", {})

        container_tags = raw_meta.get("container_tags", {}) or {}
        video_tags = (raw_meta.get("video_stream") or {}).get("tags", {}) or {}
        all_tags = {**container_tags, **video_tags}

        c2pa_info = _verify_c2pa_with_sdk(path) if path.exists() else {"sdk_available": True, "detected": False}
        evidence: list[EvidenceItem] = []
        limitations = [
            "Absence of C2PA credentials does not imply manipulation.",
        ]

        if not c2pa_info.get("sdk_available", False):
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="c2pa-python SDK is not installed; cannot cryptographically verify Content Credentials.",
                limitations=limitations + ["Install c2pa-python to enable C2PA manifest parsing and signature verification."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        score = 0.0
        if c2pa_info.get("detected"):
            ai_assertions: list[str] = c2pa_info.get("ai_assertions", [])
            generators: list[str] = c2pa_info.get("generators", [])
            actions: list[str] = c2pa_info.get("actions", [])
            val_state = c2pa_info.get("validation_state", "Unknown")
            sig_valid = bool(c2pa_info.get("signature_valid", False))
            gen_text = f" (generator: {', '.join(generators[:3])})" if generators else ""

            if not sig_valid:
                limitations.append(
                    f"C2PA manifest signature validation state is '{val_state}'; unverified claims may be tampered or self-signed."
                )

            if ai_assertions and sig_valid:
                score = 0.95
                evidence.append(
                    EvidenceItem(
                        category="provenance",
                        start_sec=0.0,
                        end_sec=0.0,
                        severity="high",
                        confidence=0.98,
                        description=(
                            f"Verified C2PA manifest ({val_state}) declares AI-generated/algorithmic media: "
                            f"{', '.join(ai_assertions)}{gen_text}."
                        ),
                        details=c2pa_info,
                    )
                )
            elif ai_assertions and not sig_valid:
                score = 0.55
                evidence.append(
                    EvidenceItem(
                        category="provenance",
                        start_sec=0.0,
                        end_sec=0.0,
                        severity="medium",
                        confidence=0.55,
                        description=(
                            f"C2PA manifest declares AI-generated media ({', '.join(ai_assertions)}){gen_text}, "
                            f"but signature validation state is '{val_state}' (not fully trusted)."
                        ),
                        details=c2pa_info,
                    )
                )
            elif not sig_valid:
                score = 0.35
                evidence.append(
                    EvidenceItem(
                        category="provenance",
                        start_sec=0.0,
                        end_sec=0.0,
                        severity="medium",
                        confidence=0.6,
                        description=(
                            f"C2PA manifest found{gen_text}, but cryptographic validation state is '{val_state}'."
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
                        confidence=0.95,
                        description=(
                            f"Verified C2PA Content Credentials ({val_state})"
                            + (f" (actions: {', '.join(actions[:5])})" if actions else "")
                            + gen_text
                            + "."
                        ),
                        details=c2pa_info,
                    )
                )
        else:
            raw_hint = path.exists() and _has_raw_c2pa_text_hints(path)
            if raw_hint or c2pa_info.get("error"):
                score = 0.15
                evidence.append(
                    EvidenceItem(
                        category="provenance",
                        start_sec=0.0,
                        end_sec=0.0,
                        severity="low",
                        confidence=0.4,
                        description=(
                            "No valid C2PA manifest could be parsed/verified by the official c2pa SDK"
                            + (
                                ", although raw C2PA-like text strings were present (ignored as untrusted/possibly spoofed)."
                                if raw_hint
                                else f" ({c2pa_info.get('error')})."
                            )
                        ),
                        details={"c2pa_verified": False, "raw_marker_hints_ignored": raw_hint, "sdk_error": c2pa_info.get("error")},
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
                        details={"c2pa_verified": False},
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

        if c2pa_info.get("detected") and c2pa_info.get("ai_assertions"):
            state_lbl = c2pa_info.get("validation_state", "Unknown")
            summary = f"C2PA manifest ({state_lbl}) declares AI-generated assertion ({', '.join(c2pa_info['ai_assertions'])})."
        elif c2pa_info.get("detected"):
            state_lbl = c2pa_info.get("validation_state", "Unknown")
            summary = f"C2PA manifest detected (validation={state_lbl}). " + (
                f"Found {len(encoder_hits)} encoder tag(s)." if encoder_hits else "No editing-software tags found."
            )
        else:
            summary = "No valid C2PA manifest found. " + (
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
            limitations=limitations,
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
