# VerityAI Accuracy Evaluation Report

> **Important disclaimer:** Datasets like **FaceForensics++**, **Celeb-DF**, and **DFDC** require accepting dataset Terms of Service and are **not** bundled in this repository. The metrics below come from running `backend/scripts/evaluate_accuracy.py` on a small **synthetic sanity-check dataset** to verify engine directionality and false-positive fixes. Before making production accuracy claims, run the same script against labelled real-world datasets.

## How to Run on Real Labelled Datasets

```bash
cd backend
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1

# Directory layout: <dataset>/real/*.mp4 and <dataset>/fake/*.mp4
python scripts/evaluate_accuracy.py --dataset /path/to/faceforensics_subset --engine face_deepfake --threshold 0.5 --out-json eval_ffpp.json --out-md eval_ffpp.md

# Or CSV manifest with columns: path,label
python scripts/evaluate_accuracy.py --manifest labels.csv --engine ai_generated --threshold 0.5 --out-json eval_aigen.json --out-md eval_aigen.md
```

The script reports **TP**, **FP**, **TN**, **FN**, **Accuracy**, **Precision**, **Recall (TPR)**, **False Positive Rate (FPR)**, **Miss Rate (FNR)**, **F1 Score**, **ROC-AUC**, and lists every false positive and miss.

---

## Synthetic Sanity-Check Results

### 1. `mirroring` (OCR Text-Reversal Engine v2.0.0)

Evaluated 3 upright text clips (`real`) vs. their horizontally mirrored copies (`fake`) at threshold `0.5`:

- **Scored:** 4/6 (2 inconclusive where Tesseract returned ambiguous/low-confidence text)
- **TP:** 2 | **FP:** 0 | **TN:** 2 | **FN (misses):** 0
- **FPR:** 0.00% | **Miss Rate (FNR):** 0.00% | **ROC-AUC:** 1.0

| Video | Label | Status | Score | Prediction |
| :--- | :--- | :--- | :--- | :--- |
| `orig_0.mp4` (`EXIT ONLY`) | real | inconclusive | — | inconclusive |
| `orig_1.mp4` (`NEWS LIVE`) | real | completed | 0.251 | real |
| `orig_2.mp4` (`SPEED LIMIT`) | real | completed | 0.000 | real |
| `mirror_0.mp4` (`EXIT ONLY` flipped) | fake | inconclusive | — | inconclusive |
| `mirror_1.mp4` (`NEWS LIVE` flipped) | fake | completed | 0.749 | fake |
| `mirror_2.mp4` (`SPEED LIMIT` flipped) | fake | completed | 0.990 | fake |

### 2. `tampering` (Scene-Cut & Static-Clip Fix)

Evaluated 3 unedited clips (including completely static clips) vs. 3 abruptly spliced clips at threshold `0.5`:

- **Scored:** 6/6 (0 inconclusive)
- **TP:** 3 | **FP:** 0 | **TN:** 3 | **FN (misses):** 0
- **FPR:** 0.00% | **Miss Rate (FNR):** 0.00% | **ROC-AUC:** 1.0

| Video | Label | Status | Score | Prediction |
| :--- | :--- | :--- | :--- | :--- |
| `smooth_pan.mp4` | real | completed | 0.000 | real |
| `static_clip.mp4` | real | completed | 0.000 | real |
| `static_gradient.mp4` | real | completed | 0.000 | real |
| `splice_1.mp4` | fake | completed | 0.850 | fake |
| `splice_2.mp4` | fake | completed | 0.600 | fake |
| `splice_3.mp4` | fake | completed | 1.000 | fake |
