"""Build a folder ready to upload as a Hugging Face Space (Docker), with the trained models,
the test-set reports and the demo studies. Training data is NOT included.

  python scripts/make_space.py                 -> space/
  hf upload <your-name>/dicom-gatekeeper space . --repo-type space

The Space runs in public-demo mode: uploads are not logged and the page says
"no real patient data".
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "space"

DOCKERFILE = """FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FORCE_CPU=1 PUBLIC_DEMO=1 ABSTAIN_THRESHOLD=0.70
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \\
 && pip install --no-cache-dir -r requirements-api.txt
COPY . .
RUN mkdir -p logs && chmod 777 logs
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
"""

README = """---
title: DICOM Gatekeeper
emoji: 🩻
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-sa-4.0
short_description: Checks an X-ray's body part from the pixels before routing
---

# DICOM Gatekeeper

Middlesex × Shealth AI Hackathon, Problem 01: Body Part Recognition. By Swayam Mohite (Dev).

Reads the pixels of an X-ray DICOM, compares the body part with the `BodyPartExamined` header,
and returns one of four verdicts: Verified, Header missing, Mismatch (held) or Needs review.

Click **Run demo studies** to try it on 11 studies from the held-out test set.

**Public research demo. Do not upload real patient data.** Uploaded files are processed in memory and not stored.

Model: two EfficientNet-B0 models (normal and robust training) averaged and temperature-calibrated.
Test set (228 X-rays, unseen patients): macro-F1 0.971, accuracy 96.5%.

Trained on the UNIFESP X-ray Body Part Classifier dataset (Kaggle, Universidade Federal de São Paulo),
licence CC BY-NC-SA 4.0. The models and demo studies are shared under the same licence, for non-commercial use.
"""


def main():
    models = ROOT / "models"
    main_model = models / "xray.pt"
    if not main_model.exists():
        sys.exit("models/xray.pt not found: train (and build the ensemble) first.")
    import torch  # only to read which member files the ensemble needs
    ck = torch.load(main_model, map_location="cpu", weights_only=False)
    needed = ["xray"] + list(ck.get("ensemble", []))
    for n in needed:
        if not (models / f"{n}.pt").exists():
            sys.exit(f"models/{n}.pt is missing (the ensemble needs it).")
    samples = sorted((ROOT / "samples").glob("*.dcm"))
    if not samples:
        sys.exit("No demo studies: run python scripts/make_samples.py first.")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "models").mkdir(parents=True)
    for d in ("src", "api", "ui"):
        shutil.copytree(ROOT / d, OUT / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for n in needed:
        shutil.copy2(models / f"{n}.pt", OUT / "models" / f"{n}.pt")
    (OUT / "samples").mkdir()
    for p in samples:
        shutil.copy2(p, OUT / "samples" / p.name)
    (OUT / "reports").mkdir()
    for p in (ROOT / "reports").glob("*"):  # metrics, metadata comparison and plots for the Model report tab
        if p.is_file() and p.suffix in (".json", ".png") and "_xray" in p.name and not p.name.startswith(("preds_", "dedup_")):
            shutil.copy2(p, OUT / "reports" / p.name)
    shutil.copy2(ROOT / "requirements-api.txt", OUT / "requirements-api.txt")
    (OUT / "Dockerfile").write_text(DOCKERFILE)
    (OUT / "README.md").write_text(README)
    (OUT / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n*.png filter=lfs diff=lfs merge=lfs -text\n"
                                         "*.dcm filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"space/ ready: {len(needed)} model files, {len(samples)} demo studies, {size:.0f} MB")
    print(json.dumps({"models": needed}, indent=None))


if __name__ == "__main__":
    main()
