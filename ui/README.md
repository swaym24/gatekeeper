# DICOM Gatekeeper: body part recognition for X-ray, CT and MRI

Identifies the body part / region of a radiology scan from the pixels alone, compares it with the
DICOM header, and flags studies that should not be auto-routed (header mismatch or low confidence).
Built for the Middlesex × Shealth AI Hackathon, Problem 1, by Swayam Mohite (Dev).

## Quick start for judges (no Python needed)

The trained models (`models/`), the test-set reports (`reports/`) and 11 demo studies (`samples/`) are included.
```bash
docker compose up --build        # first build 5-10 min (downloads Python + CPU PyTorch)
```
Open http://localhost:8000 and click **Run demo studies**. Expected: 9 Verified, 1 Header missing,
1 Mismatch (a knee whose header says CHEST is held instead of routed). The **Model report** tab shows the
test-set results. Stop with Ctrl+C. Retraining needs the dataset (see DATASETS.md) and the steps below.

## Results (X-ray, 228 test images from 107 unseen patients)

| Metric | Value |
| --- | --- |
| Macro-F1 | **0.971** (95% range 0.947 to 0.990) |
| Accuracy | 96.5% (220 of 228) |
| Auto-routed at confidence >= 0.70 | 94%, of which 98.6% correct |
| Errors caught by human review | 5 of 8 |
| Calibration error (ECE) after temperature scaling | 0.033 |
| Header-only models (same test set) | macro-F1 0.07 to 0.09 |
| Train vs test macro-F1 (memorising check) | 0.984 vs 0.971 |
| Worst case in the stress test (noise, blur, low resolution, JPEG, exposure, rotation, zoom) | 0.904 |

Final model: two EfficientNet-B0 models (one trained normally, one with `--robust` scanner-style augmentation),
probabilities averaged (`src/ensemble.py`). It was chosen from three candidates and also scores best on the
validation split (0.927 vs 0.910 and 0.912). CT and MRI: the series-level pipeline is built and tested on synthetic
data (see below); no CT/MRI model was trained before the deadline.

## Setup (once)

Python 3.11 to 3.14.
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # unit tests: DICOM loading, label mapping, leakage, duplicates
```

## X-ray (UNIFESP)

Put the dataset in `data/raw/unifesp/` (the folder holding `train.csv` and `train/`), then either run
everything with `bash scripts/run_xray.sh`, or step by step:

| Step | Command | What it does | Output |
| --- | --- | --- | --- |
| 0 | `python -m src.preprocess inspect --raw data/raw/unifesp` | Looks at the raw data, changes nothing | printed |
| 1 | `python -m src.preprocess unifesp --raw data/raw/unifesp --out data/processed/xray` | DICOM -> PNG: modality + VOI LUT, MONOCHROME1 inversion, aspect-preserving resize to 256 | `data/processed/xray/manifest.csv` |
| 2 | `python -m src.split --manifest data/processed/xray/manifest.csv` | Removes near-duplicates, splits 70/15/15 by patient (and study) | `manifest_split.csv`, `reports/dedup_xray.json` |
| 3 | `pytest -q` | Must pass: includes the no-leakage check on the real split | |
| 4 | `python -m src.eda --manifest data/processed/xray/manifest_split.csv --name xray` | Class balance, header completeness and reliability, image montage per class | `reports/eda_xray/` |
| 5a | `python -m src.train --manifest data/processed/xray/manifest_split.csv --name xray_base` | EfficientNet-B0, class-weighted, early stopping on validation macro-F1 | `models/xray_base.pt` |
| 5b | `python -m src.train --manifest data/processed/xray/manifest_split.csv --name xray_robust --robust --epochs 25 --patience 5` | Same, also trained on blurred, noisy, low-resolution and JPEG copies | `models/xray_robust.pt` |
| 5c | `python -m src.ensemble --name xray --members xray_base,xray_robust` | The final model: averages the two | `models/xray.pt` |
| 6 | `python -m src.evaluate --manifest data/processed/xray/manifest_split.csv --name xray` | Macro-F1, per class, confusion matrix, calibration, abstain curve, header audit, failures | `reports/summary_xray.md` + plots |
| 7 | `python -m src.metadata_model --manifest data/processed/xray/manifest_split.csv --name xray` | Header-only models vs image model vs fused | `reports/metadata_xray.md` |
| 8 | `python -m src.explain --manifest data/processed/xray/manifest_split.csv --name xray` | Train/val/test gap, learning curve, Grad-CAM heatmaps | `reports/overfit_xray.md`, `gradcam_xray.png` |
| 9 | `python -m src.stress_test --manifest data/processed/xray/manifest_split.csv --name xray` | Test images altered to imitate other scanners | `reports/stress_xray.md` |
| 10 | `python scripts/make_samples.py` | 11 demo DICOMs from the test split, 2 planted errors | `samples/` |

Training picks the GPU automatically: NVIDIA (cuda), Apple Silicon (mps), else CPU.

## The app: worklist page + API

Worklist features: urgent-first sorting (mismatch, review, header missing, verified), click a count to filter,
a per-study Grad-CAM view ("Where it looked"), one-click "Approve all verified", keyboard triage
(arrow keys, A to approve or set the header, H for the heatmap, Esc to clear the filter), CSV export, an audit log,
and an adjustable review threshold.

After training, build the demo studies from the held-out test set, then start the app:
```bash
python scripts/make_samples.py                      # samples/study_XX.dcm + samples/KEY.md (presenter's answer key)
uvicorn api.main:app --port 8000                    # without Docker, then open http://localhost:8000
docker compose up --build                           # with Docker, then open http://localhost:8000
docker compose --profile pacs up --build            # plus an Orthanc PACS on http://localhost:8042
```
Drop DICOM files on the page (or click **Run demo studies**). Each study gets one verdict:

| Verdict | Meaning | Routed to |
| --- | --- | --- |
| Verified | Header and image agree, model confident | The body part's worklist |
| Header missing | Header empty, model confident: header can be filled in | The body part's worklist |
| Mismatch | Header and image disagree, model confident | Held until the header is fixed |
| Needs review | Model below the confidence threshold, or no model for this modality | A person |

The slider sets the confidence threshold live. Approvals and corrections are written to `logs/audit.jsonl`.
From the command line: `python -m src.inference file.dcm`.

## CT / MRI

Each folder of slices for one body region (nested or flat) is grouped into series by `SeriesInstanceUID`;
5 slices at 10-90 % depth are kept per series, and evaluation averages them into one prediction per series.
```bash
python -m src.preprocess series --raw data/raw/ct_brain --label Brain --modality CT --out data/processed/ct
python -m src.preprocess series --raw data/raw/ct_spine --label Spine --modality CT --out data/processed/ct
# ... one call per region, then the same split / eda / train / evaluate / metadata_model steps with --name ct
```

## Project layout
```
src/dicom_io.py        DICOM loading, windowing, MONOCHROME1, multi-frame, letterbox, slice order
src/labels.py          dataset labels -> brief classes; header text -> classes; routing queues
src/preprocess.py      inspect | unifesp | series  -> PNG + manifest.csv
src/split.py           duplicate removal + patient/study-grouped stratified split + leakage check
src/eda.py             exploratory analysis and the label-check montage
src/train.py           per-modality classifier
src/evaluate.py        metrics, calibration, abstain, header audit, failure analysis
src/metadata_model.py  metadata features vs image features
src/model.py           model, transforms (incl. --robust augmentation), ensemble loader
src/ensemble.py        combine trained models into one averaged model
src/explain.py         memorising check, learning curve, Grad-CAM
src/stress_test.py     robustness to scanner-style changes
src/inference.py       the gatekeeper: DICOM -> body part, verdict, routing queue
api/main.py            FastAPI app serving the API and the page
ui/index.html          the worklist page
scripts/make_samples.py  demo studies from the test split, incl. a planted header mismatch
tests/                 unit tests + fake-data generator for smoke tests
scripts/run_xray.sh    the X-ray pipeline in one command
docker/Dockerfile      CPU image for Intel/AMD and ARM
docker-compose.yml     gatekeeper app (+ optional Orthanc PACS with --profile pacs)
DATASETS.md            sources, sizes, labels, licences, assumptions
```

## References

1. UNIFESP X-ray Body Part Classifier Competition. Kaggle, Universidade Federal de São Paulo. Licence CC BY-NC-SA 4.0.
2. Tan, M. and Le, Q. V. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019. Pretrained ImageNet weights (`efficientnet_b0`) from the timm library.
3. Guo, C. et al. On Calibration of Modern Neural Networks. ICML 2017 (temperature scaling).
4. Selvaraju, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.
5. Hendrycks, D. and Dietterich, T. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019 (inspired the stress test).
6. NEMA. DICOM Standard, PS3.3 (Body Part Examined, Photometric Interpretation).
7. Software: PyTorch, timm, pydicom, pylibjpeg, scikit-learn, pandas, imagehash, FastAPI, Docker, Orthanc.
8. AI assistance: Claude (Anthropic) helped write code, analysis, slides and documentation. All reported results come from running this code on the data.
