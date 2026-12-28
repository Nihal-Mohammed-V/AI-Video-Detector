"""Stage 1 Mirrored / Flipped Video Detection Engine using OCR text-reversal analysis."""

import re
import shutil
import time
from typing import Any

import cv2
import numpy as np

from app.engines.base import DetectionEngine, EngineResult, EvidenceItem
from app.services.sampler import SampledFrame

_ALPHA_RE = re.compile(r"[A-Za-z]")
_CLEAN_RE = re.compile(r"[^A-Za-z0-9]")


def _ocr_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def _score_ocr_image(gray: np.ndarray, *, min_conf: int = 55) -> tuple[int, float, list[str]]:
    """Run Tesseract OCR on a grayscale image and return (word_count, total_conf, sample_words)."""
    import pytesseract
    from pytesseract import Output

    # Upscale small frames so Tesseract can reliably segment characters.
    h, w = gray.shape[:2]
    if w < 640:
        scale = 640.0 / max(1, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # Light contrast normalization helps on low-contrast overlays.
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    best_count = 0
    best_conf = 0.0
    best_words: list[str] = []

    for psm in (11, 6):
        data = pytesseract.image_to_data(norm, output_type=Output.DICT, config=f"--oem 3 --psm {psm}")
        words: list[str] = []
        total_conf = 0.0
        n = len(data.get("text", []))
        for i in range(n):
            raw = (data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                continue
            if conf < min_conf:
                continue
            cleaned = _CLEAN_RE.sub("", raw)
            # Require at least 3 chars and 2 ASCII letters to ignore OCR noise/digits.
            if len(cleaned) < 3 or len(_ALPHA_RE.findall(cleaned)) < 2:
                continue
            words.append(cleaned)
            total_conf += conf
        if total_conf > best_conf:
            best_conf = total_conf
            best_count = len(words)
            best_words = words
        if best_count >= 2:
            break

    return best_count, best_conf, best_words[:8]


class MirroringEngine(DetectionEngine):
    """Detects horizontally mirrored videos by comparing OCR readability on normal vs. flipped frames."""

    name = "mirroring_screening_v1"
    version = "2.0.0"
    category = "mirroring"

    def __init__(self, max_ocr_frames: int = 4) -> None:
        self.max_ocr_frames = max_ocr_frames

    def analyze(self, video_path: str, context: dict[str, Any]) -> EngineResult:
        t0 = time.perf_counter()
        frames: list[SampledFrame] = context.get("sampled_frames", [])

        if not frames:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="No frames available to evaluate mirroring.",
                limitations=["No sampled frames provided."],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        if not _ocr_available():
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary="OCR backend unavailable; cannot verify text orientation for mirroring detection.",
                limitations=[
                    "Install pytesseract and the system tesseract-ocr binary to enable reversed-text mirroring detection.",
                    "Horizontal flip self-correlation was removed because it produces identical scores for original and mirrored videos.",
                ],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        # Evenly subsample frames to keep OCR fast on CPU.
        if len(frames) > self.max_ocr_frames:
            idxs = np.linspace(0, len(frames) - 1, self.max_ocr_frames, dtype=int)
            ocr_frames = [frames[int(i)] for i in idxs]
        else:
            ocr_frames = frames

        normal_words = 0
        flipped_words = 0
        normal_conf = 0.0
        flipped_conf = 0.0
        normal_samples: list[str] = []
        flipped_samples: list[str] = []

        for f in ocr_frames:
            gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
            flipped = cv2.flip(gray, 1)

            nw, nc, n_sample = _score_ocr_image(gray)
            fw, fc, f_sample = _score_ocr_image(flipped)

            normal_words += nw
            normal_conf += nc
            flipped_words += fw
            flipped_conf += fc
            if n_sample and len(normal_samples) < 8:
                normal_samples.extend(n_sample[: 8 - len(normal_samples)])
            if f_sample and len(flipped_samples) < 8:
                flipped_samples.extend(f_sample[: 8 - len(flipped_samples)])

        details: dict[str, Any] = {
            "ocr_frames_checked": len(ocr_frames),
            "normal_word_count": normal_words,
            "flipped_word_count": flipped_words,
            "normal_conf_sum": round(normal_conf, 1),
            "flipped_conf_sum": round(flipped_conf, 1),
            "normal_sample_words": normal_samples,
            "flipped_sample_words": flipped_samples,
        }

        if normal_words == 0 and flipped_words == 0:
            return EngineResult(
                engine_name=self.name,
                engine_version=self.version,
                category=self.category,
                status="inconclusive",
                score=None,
                summary=(
                    f"No high-confidence readable text found across {len(ocr_frames)} OCR-checked frame(s); "
                    "mirroring could not be determined."
                ),
                limitations=[
                    "OCR text-reversal detection requires visible, legible text (signs, captions, overlays, clothing prints).",
                    "Videos without text cannot be conclusively classified as mirrored or unmirrored by OCR alone.",
                ],
                evidence=[],
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        denom = normal_conf + flipped_conf
        flip_ratio = flipped_conf / denom if denom > 0 else 0.5
        evidence: list[EvidenceItem] = []

        flipped_wins = (flipped_conf > normal_conf * 1.35) and (
            flipped_words >= normal_words + 1 or (normal_words == 0 and flipped_words >= 1)
        )
        normal_wins = (normal_conf > flipped_conf * 1.35) and (
            normal_words >= flipped_words + 1 or (flipped_words == 0 and normal_words >= 1)
        )

        if flipped_wins:
            score = round(float(np.clip(flip_ratio, 0.55, 0.99)), 3)
            severity = "high" if flip_ratio >= 0.8 else "medium"
            sample_str = ", ".join(flipped_samples[:5])
            evidence.append(
                EvidenceItem(
                    category="mirroring",
                    start_sec=ocr_frames[0].timestamp_sec,
                    end_sec=ocr_frames[-1].timestamp_sec,
                    severity=severity,
                    confidence=score,
                    description=(
                        f"Reversed text detected: horizontally flipped frames produced more readable text "
                        f"({flipped_words} words, conf={flipped_conf:.0f}) than original orientation "
                        f"({normal_words} words, conf={normal_conf:.0f}). Sample flipped text: {sample_str}."
                    ),
                    details=details,
                )
            )
            summary = (
                f"Likely mirrored video: flipped OCR ({flipped_words} words, conf={flipped_conf:.0f}) "
                f"outperformed normal OCR ({normal_words} words, conf={normal_conf:.0f})."
            )
            status = "completed"
        elif normal_wins:
            score = round(float(np.clip(flip_ratio, 0.0, 0.35)), 3)
            summary = (
                f"Text reads normally in original orientation ({normal_words} words, conf={normal_conf:.0f} "
                f"vs flipped {flipped_words} words, conf={flipped_conf:.0f}). No mirroring detected."
            )
            status = "completed"
        else:
            score = None
            summary = (
                f"Ambiguous OCR orientation signal (normal: {normal_words} words / conf={normal_conf:.0f}; "
                f"flipped: {flipped_words} words / conf={flipped_conf:.0f})."
            )
            status = "inconclusive"

        return EngineResult(
            engine_name=self.name,
            engine_version=self.version,
            category=self.category,
            status=status,
            score=score,
            summary=summary,
            limitations=[
                "OCR accuracy depends on text size, contrast, rotation, motion blur, and language packs (default: eng).",
                "Stylized logos or vertically symmetric characters can yield ambiguous confidence scores.",
            ],
            evidence=evidence,
            execution_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
