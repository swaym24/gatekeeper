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
from PIL import Image

from .dicom_io import letterbox, read_header, to_display
from .labels import QUEUE_FOR, header_to_class

# torch is only imported when there is no ONNX export of a model (see scripts/export_onnx.py).
# With the .onnx files the app runs on onnxruntime + numpy and needs roughly 200 MB instead of 900 MB.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

MODALITY_TO_MODEL = {"CR": "xray", "DX": "xray", "XR": "xray", "RG": "xray", "MG": None,
                     "CT": "ct", "MR": "mri"}


class Gatekeeper:
    def __init__(self, models_dir: str = "models", reports_dir: str = "reports", threshold: float = 0.70,
                 device: str | None = None):
        self.threshold = threshold
        self.device = device
        self.models: dict[str, dict] = {}
        import importlib.util
        use_onnx = os.environ.get("USE_TORCH") != "1" and importlib.util.find_spec("onnxruntime") is not None
        for name in ("xray", "ct", "mri"):
            onnx_meta = Path(models_dir) / f"{name}.onnx.json"
            path = Path(models_dir) / f"{name}.pt"
            if use_onnx and onnx_meta.exists():
                entry = _load_onnx(onnx_meta)
                self.device = "cpu (onnxruntime)"
            elif path.exists():
                entry = self._load_torch(path)
            else:
                continue
            t, curve, n_test = 1.0, None, None
            mpath = Path(reports_dir) / f"metrics_{name}.json"
            if mpath.exists():
                mj = json.load(open(mpath))
                t, curve, n_test = float(mj.get("temperature", 1.0)), mj.get("coverage_curve"), mj.get("n")
            self.models[name] = {**entry, "temperature": t, "curve": curve, "n_test": n_test}
        if self.device is None:
            self.device = "cpu"

    def _load_torch(self, path: Path) -> dict:
        from .model import load_model, make_tf, pick_device
        if self.device is None or self.device.startswith("cpu ("):
            self.device = "cpu" if os.environ.get("FORCE_CPU") else pick_device()
        m, ck = load_model(path, self.device)
        return {"backend": "torch", "model": m, "classes": ck["classes"], "members": ck.get("ensemble"),
                "tf": make_tf(False, ck.get("img_size", 224))}

    def info(self) -> dict:
        return {"device": self.device, "threshold": self.threshold,
                "models": {k: {"classes": v["classes"], "temperature": v["temperature"], "members": v.get("members"),
                               "coverage_curve": v.get("curve"), "n_test": v.get("n_test")}
                           for k, v in self.models.items()}}

    def _classify(self, name: str, img256: np.ndarray) -> np.ndarray:
        mdl = self.models[name]
        if mdl["backend"] == "onnx":
            logits = _onnx_forward(mdl, img256)[0][0] / mdl["temperature"]
        else:
            import torch
            with torch.no_grad():
                x = mdl["tf"](Image.fromarray(img256)).unsqueeze(0).to(self.device)
                logits = mdl["model"](x).float().cpu().numpy()[0] / mdl["temperature"]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def _heatmap(self, name: str, img256: np.ndarray, target: int) -> np.ndarray:
        mdl = self.models[name]
        if mdl["backend"] == "onnx":
            return _onnx_forward(mdl, img256, cam_target=target)[1]
        from .model import gradcam
        x = mdl["tf"](Image.fromarray(img256)).unsqueeze(0).to(self.device)
        return gradcam(mdl["model"], x, target)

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
                cam = self._heatmap(model_name, img256, classes.index(out["prediction"]))
                out["heatmap"] = _png_b64(_overlay(img256, cam))
            except Exception:
                out["heatmap"] = None
        return out


def _load_onnx(meta_path: Path) -> dict:
    import onnxruntime as ort
    meta = json.loads(meta_path.read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", 1))
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False  # keeps memory flat between requests on a small server
    members = [{"session": ort.InferenceSession(str(meta_path.parent / m["file"]), opts, providers=["CPUExecutionProvider"]),
                "w": np.asarray(m["fc_weight"], np.float32), "b": np.asarray(m["fc_bias"], np.float32)}
               for m in meta["members"]]
    return {"backend": "onnx", "sessions": members, "classes": meta["classes"], "members": meta.get("ensemble"),
            "img_size": meta.get("img_size", 224)}


def _onnx_forward(mdl: dict, img256: np.ndarray, cam_target: int | None = None):
    """Same maths as the PyTorch path: Resize -> ToTensor -> Normalize, members' softmax averaged
    (returned as log-probabilities, like src.model.Ensemble). With cam_target, also the Grad-CAM map:
    for EfficientNet (features -> global average pool -> linear) the Grad-CAM weights are exactly the
    classifier row divided by H*W, so no gradients are needed."""
    size = mdl["img_size"]
    im = Image.fromarray(img256).convert("RGB").resize((size, size), Image.BILINEAR)
    x = ((np.asarray(im, np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    probs, cams = [], []
    for m in mdl["sessions"]:
        logits, feats = m["session"].run(None, {"image": x})
        e = np.exp(logits[0] - logits[0].max())
        probs.append(e / e.sum())
        if cam_target is not None:
            a = feats[0]  # C x h x w
            cam = np.maximum((m["w"][cam_target][:, None, None] * a).sum(0) / (a.shape[1] * a.shape[2]), 0)
            cam = _bilinear(cam, size, size)
            cam = cam - cam.min()
            cams.append(cam / (cam.max() + 1e-8))
    logp = np.log(np.clip(np.mean(probs, 0), 1e-8, None))[None]
    if cam_target is None:
        return logp, None
    c = np.mean(cams, 0) if len(cams) > 1 else cams[0]
    return logp, (c / (c.max() + 1e-8) if len(cams) > 1 else c)


def _bilinear(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resize matching torch.nn.functional.interpolate(align_corners=False)."""
    def idx(n_in, n_out):
        src = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, None)
        i0 = np.minimum(np.floor(src).astype(int), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0).astype(np.float32)
    y0, y1, fy = idx(a.shape[0], h)
    x0, x1, fx = idx(a.shape[1], w)
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return (top * (1 - fy)[:, None] + bot * fy[:, None]).astype(np.float32)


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
