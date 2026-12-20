"""The gatekeeper: DICOM in -> body part, confidence, header check, verdict, routing queue.

  python -m src.inference path/to/file.dcm         # one file from the command line

Verdicts (what the worklist shows):
  verified        header and image agree, model confident             -> auto-route
  header_missing  header empty, model confident: header can be filled -> auto-route
  mismatch        header and image disagree, model confident          -> stop, fix header
  review          model not confident, or no model for this modality  -> human looks
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pydicom
import torch
from PIL import Image

from .dicom_io import letterbox, read_header, to_display
from .labels import QUEUE_FOR, header_to_class
from .model import gradcam, load_model, make_tf, pick_device

MODALITY_TO_MODEL = {"CR": "xray", "DX": "xray", "XR": "xray", "RG": "xray", "MG": None,
                     "CT": "ct", "MR": "mri"}


class Gatekeeper:
    def __init__(self, models_dir: str = "models", reports_dir: str = "reports", threshold: float = 0.70,
                 device: str | None = None):
        self.threshold = threshold
        self.device = device or ("cpu" if os.environ.get("FORCE_CPU") else pick_device())
        self.models: dict[str, dict] = {}
        for name in ("xray", "ct", "mri"):
            path = Path(models_dir) / f"{name}.pt"
            if not path.exists():
                continue
            m, ck = load_model(path, self.device)
            t, curve, n_test = 1.0, None, None
            mpath = Path(reports_dir) / f"metrics_{name}.json"
            if mpath.exists():
                mj = json.load(open(mpath))
                t, curve, n_test = float(mj.get("temperature", 1.0)), mj.get("coverage_curve"), mj.get("n")
            self.models[name] = {"model": m, "classes": ck["classes"], "temperature": t, "members": ck.get("ensemble"), "curve": curve, "n_test": n_test,
                                 "tf": make_tf(False, ck.get("img_size", 224))}

    def info(self) -> dict:
        return {"device": self.device, "threshold": self.threshold,
                "models": {k: {"classes": v["classes"], "temperature": v["temperature"], "members": v.get("members"),
                               "coverage_curve": v.get("curve"), "n_test": v.get("n_test")}
                           for k, v in self.models.items()}}

    @torch.no_grad()
    def _classify(self, name: str, img256: np.ndarray) -> np.ndarray:
        mdl = self.models[name]
        x = mdl["tf"](Image.fromarray(img256)).unsqueeze(0).to(self.device)
        logits = mdl["model"](x).float().cpu().numpy()[0] / mdl["temperature"]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predict_dicom(self, data: bytes | str, name: str = "") -> dict:
        t0 = time.perf_counter()
        ds = pydicom.dcmread(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data, force=True)
        if "PhotometricInterpretation" not in ds and int(ds.get("SamplesPerPixel", 1) or 1) == 1:
            ds.PhotometricInterpretation = "MONOCHROME2"
        hdr = read_header(ds)
        img256 = letterbox(to_display(ds), 256)
        modality = (hdr.get("Modality") or "").upper()
        model_name = MODALITY_TO_MODEL.get(modality, "xray" if modality in ("", "OT") else None)
        out = {"file": name, "modality": modality or "unknown", "header_raw": hdr.get("BodyPartExamined"),
               "study_description": hdr.get("StudyDescription"), "patient_id": hdr.get("PatientID"),
               "preview": _png_b64(img256)}

        if model_name not in self.models:
            out.update({"model": None, "prediction": None, "confidence": None, "top3": [],
                        "header_class": None, "verdict": "review", "queue": "Manual triage",
                        "reason": f"No model trained for modality {out['modality']} yet: sent to a person."})
        else:
            probs = self._classify(model_name, img256)
            classes = self.models[model_name]["classes"]
            order = np.argsort(-probs)
            pred, conf = classes[order[0]], float(probs[order[0]])
            hcls = header_to_class(hdr.get("BodyPartExamined"), classes)
            verdict, reason = decide(pred, conf, hcls, self.threshold)
            out.update({"model": model_name, "prediction": pred, "confidence": conf,
                        "top3": [{"label": classes[i], "p": float(probs[i])} for i in order[:3]],
                        "multi_region": bool(probs[order[1]] >= 0.25 and probs[order[0]] - probs[order[1]] < 0.30),
                        "header_class": hcls, "verdict": verdict, "reason": reason,
                        "queue": QUEUE_FOR.get(pred, "General") if verdict in ("verified", "header_missing") else
                        ("Hold: fix header" if verdict == "mismatch" else "Human review")})
        out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if out.get("prediction") and os.environ.get("NO_HEATMAP") != "1":
            try:  # where the model looked, for the study-detail view; never blocks a verdict
                mdl = self.models[model_name]
                x = mdl["tf"](Image.fromarray(img256)).unsqueeze(0).to(self.device)
                cam = gradcam(mdl["model"], x, classes.index(out["prediction"]))
                out["heatmap"] = _png_b64(_overlay(img256, cam))
            except Exception:
                out["heatmap"] = None
        return out


def decide(pred: str, conf: float, header_class: str | None, threshold: float) -> tuple[str, str]:
    if conf < threshold:
        return "review", f"Model is only {conf:.0%} sure (below {threshold:.0%}): a person should check."
    if header_class is None:
        return "header_missing", f"Header has no body part. Image shows {pred} ({conf:.0%}): header can be filled in."
    if header_class != pred:
        return "mismatch", f"Header says {header_class}, image shows {pred} ({conf:.0%}). Do not auto-route."
    return "verified", f"Header and image agree: {pred} ({conf:.0%})."


def _overlay(img256: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Warm heat colours over the grayscale image: transparent where the model did not look."""
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img256.shape[1::-1], Image.BILINEAR)) / 255.0
    gray = img256.astype(np.float32) if img256.ndim == 3 else np.repeat(img256[..., None], 3, 2).astype(np.float32)
    heat = np.stack([np.clip(cam * 2.2, 0, 1), np.clip(cam * 2.2 - 1.0, 0, 1), np.clip(cam * 3 - 2.4, 0, 1) * 0.6], -1) * 255
    alpha = (np.clip((cam - 0.25) / 0.6, 0, 1) * 0.65)[..., None]
    return (gray * (1 - alpha) + heat * alpha).astype(np.uint8)


def _png_b64(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    gk = Gatekeeper()
    for f in sys.argv[1:]:
        r = gk.predict_dicom(f, Path(f).name)
        r.pop("preview"); r.pop("heatmap", None)
        print(json.dumps(r, indent=2))
