#!/usr/bin/env python3
"""Evaluate VerityAI detection accuracy on a labelled dataset of real and fake videos.

Supports either:
  1. A directory containing `real/` and `fake/` subdirectories:
       python scripts/evaluate_accuracy.py --dataset /path/to/ffpp_subset --engine face_deepfake
  2. A CSV manifest with columns `path,label` (label in {real, fake, 0, 1}):
       python scripts/evaluate_accuracy.py --manifest labels.csv --engine ai_generated

Reports:
  - True Positives (TP), False Positives (FP), True Negatives (TN), False Negatives (FN)
  - Accuracy, Precision, Recall (TPR), False Positive Rate (FPR), Miss Rate (FNR), F1
  - ROC-AUC (computed via Mann-Whitney U / rank sum when both classes are present)
  - Per-video predictions and errors (false positives and misses)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.ai_generated import AIGenDetectionEngine  # noqa: E402
from app.engines.face_deepfake import FaceDeepfakeEngine  # noqa: E402
from app.engines.face_presence import FacePresenceEngine  # noqa: E402
from app.engines.mirroring import MirroringEngine  # noqa: E402
from app.engines.tampering import TamperingScreeningEngine  # noqa: E402
from app.services.sampler import sample_video_frames  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}


def _parse_label(raw: str) -> int:
    val = raw.strip().lower()
    if val in ("fake", "1", "manipulated", "ai", "mirrored", "tampered", "true", "yes"):
        return 1
    if val in ("real", "0", "original", "authentic", "clean", "false", "no"):
        return 0
    raise ValueError(f"Unrecognized label: {raw!r}")


def load_dataset_items(dataset_dir: Path | None, manifest_path: Path | None) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    if manifest_path is not None:
        base = manifest_path.parent
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = Path(row["path"])
                if not p.is_absolute():
                    p = (base / p).resolve()
                items.append((p, _parse_label(row["label"])))
        return items

    assert dataset_dir is not None
    for sub, label in (("real", 0), ("fake", 1)):
        folder = dataset_dir / sub
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                items.append((p, label))
    return items


def compute_roc_auc(y_true: list[int], y_score: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def run_engine_on_video(engine_name: str, video_path: Path, max_samples: int) -> dict[str, Any]:
    sample_batch = sample_video_frames(str(video_path), max_samples=max_samples, max_width=640)
    context: dict[str, Any] = {
        "sampled_frames": sample_batch.frames,
        "total_decoded_frames": sample_batch.total_decoded_frames,
        "pts_anomalies": sample_batch.pts_anomalies,
        "raw_metadata": {},
        "mode": "local",
    }

    if engine_name == "face_deepfake":
        FacePresenceEngine().analyze(str(video_path), context)
        result = FaceDeepfakeEngine().analyze(str(video_path), context)
    elif engine_name == "ai_generated":
        result = AIGenDetectionEngine().analyze(str(video_path), context)
    elif engine_name == "tampering":
        result = TamperingScreeningEngine().analyze(str(video_path), context)
    elif engine_name == "mirroring":
        result = MirroringEngine().analyze(str(video_path), context)
    else:
        raise ValueError(f"Unsupported engine: {engine_name}")

    return result.model_dump()


def compute_metrics(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    scored = [r for r in records if r["status"] == "completed" and r["score"] is not None]
    inconclusive = [r for r in records if r["status"] != "completed" or r["score"] is None]

    tp = fp = tn = fn = 0
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []

    for r in scored:
        pred = 1 if r["score"] >= threshold else 0
        y = r["label"]
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
            false_positives.append(r)
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
            false_negatives.append(r)

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    auc = compute_roc_auc([r["label"] for r in scored], [r["score"] for r in scored])

    return {
        "total_videos": len(records),
        "scored_videos": total,
        "inconclusive_or_skipped": len(inconclusive),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "miss_rate_fnr": round(fnr, 4),
        "roc_auc": auc,
        "false_positives": [
            {"path": r["path"], "score": r["score"], "summary": r["summary"]} for r in false_positives
        ],
        "misses_false_negatives": [
            {"path": r["path"], "score": r["score"], "summary": r["summary"]} for r in false_negatives
        ],
    }


def render_markdown_report(engine_name: str, metrics: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        f"# VerityAI Accuracy Evaluation — `{engine_name}`",
        "",
        f"- **Videos evaluated:** {metrics['total_videos']} ({metrics['scored_videos']} scored, {metrics['inconclusive_or_skipped']} inconclusive/skipped)",
        f"- **Score threshold:** {metrics['threshold']}",
        "",
        "## Confusion Matrix & Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| True Positives (TP) | {metrics['tp']} |",
        f"| False Positives (FP) | {metrics['fp']} |",
        f"| True Negatives (TN) | {metrics['tn']} |",
        f"| Misses / False Negatives (FN) | {metrics['fn']} |",
        f"| Accuracy | {metrics['accuracy']:.2%} |",
        f"| Precision | {metrics['precision']:.2%} |",
        f"| Recall (TPR) | {metrics['recall']:.2%} |",
        f"| False Positive Rate (FPR) | {metrics['false_positive_rate']:.2%} |",
        f"| Miss Rate (FNR) | {metrics['miss_rate_fnr']:.2%} |",
        f"| F1 Score | {metrics['f1']:.4f} |",
        f"| ROC-AUC | {metrics['roc_auc'] if metrics['roc_auc'] is not None else 'N/A'} |",
        "",
        "## Per-Video Breakdown",
        "",
        "| Video | Label | Status | Score | Prediction |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    thr = metrics["threshold"]
    for r in records:
        lbl = "fake" if r["label"] == 1 else "real"
        sc = f"{r['score']:.3f}" if r["score"] is not None else "—"
        if r["status"] != "completed" or r["score"] is None:
            pred = r["status"]
        else:
            pred = "fake" if r["score"] >= thr else "real"
        lines.append(f"| `{Path(r['path']).name}` | {lbl} | {r['status']} | {sc} | {pred} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VerityAI accuracy on labelled real/fake videos.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", type=Path, help="Directory containing real/ and fake/ video folders.")
    src.add_argument("--manifest", type=Path, help="CSV manifest with columns: path,label")
    parser.add_argument(
        "--engine",
        choices=["face_deepfake", "ai_generated", "tampering", "mirroring"],
        required=True,
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Score threshold for predicting fake.")
    parser.add_argument("--max-samples", type=int, default=24, help="Max sampled frames per video.")
    parser.add_argument("--out-json", type=Path, help="Optional path to save full JSON report.")
    parser.add_argument("--out-md", type=Path, help="Optional path to save Markdown summary.")
    args = parser.parse_args()

    items = load_dataset_items(args.dataset, args.manifest)
    if not items:
        print("No labelled videos found. Expected real/ and fake/ subdirs or a populated CSV manifest.")
        return 1

    records: list[dict[str, Any]] = []
    for path, label in items:
        if not path.exists():
            records.append(
                {
                    "path": str(path),
                    "label": label,
                    "status": "missing",
                    "score": None,
                    "summary": "File not found.",
                    "execution_ms": 0.0,
                }
            )
            continue
        res = run_engine_on_video(args.engine, path, max_samples=args.max_samples)
        records.append(
            {
                "path": str(path),
                "label": label,
                "status": res["status"],
                "score": res["score"],
                "summary": res["summary"],
                "execution_ms": res["execution_ms"],
            }
        )

    metrics = compute_metrics(records, threshold=args.threshold)
    md = render_markdown_report(args.engine, metrics, records)
    print(md)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"engine": args.engine, "metrics": metrics, "records": records}, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
