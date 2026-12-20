"""DICOM Gatekeeper API + web page.

  uvicorn api.main:app --port 8000          (from the project folder)
  then open http://localhost:8000

Endpoints
  GET  /api/health                 models loaded, device, threshold
  GET  /api/samples                bundled demo studies
  POST /api/predict                upload one or more DICOM files
  POST /api/predict-sample/{name}  run a bundled demo study
  GET  /api/report                 test-set metrics for the "Model report" tab
  POST /api/audit                  record approve / override
  GET  /api/audit                  last 50 audit entries
  GET  /api/pacs                   scan studies stored in Orthanc (if ORTHANC_URL is set)
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.inference import Gatekeeper

ROOT = Path(os.environ.get("APP_ROOT", Path(__file__).resolve().parent.parent))
MODELS, REPORTS, SAMPLES, LOGS, UI = (ROOT / d for d in ("models", "reports", "samples", "logs", "ui"))
THRESHOLD = float(os.environ.get("ABSTAIN_THRESHOLD", 0.70))
ORTHANC_URL = os.environ.get("ORTHANC_URL", "").rstrip("/")
PUBLIC_DEMO = os.environ.get("PUBLIC_DEMO") == "1"  # hosted demo: uploads are not logged and patient IDs are not returned

app = FastAPI(title="DICOM Gatekeeper", version="1.0")
gk = Gatekeeper(str(MODELS), str(REPORTS), THRESHOLD)
LOGS.mkdir(parents=True, exist_ok=True)
_pacs_cache: dict[str, dict] = {}


@app.get("/api/health")
def health():
    return {"status": "ok" if gk.models else "no model loaded: train first or put models/xray.pt in place",
            "pacs": _pacs_up(), "public_demo": PUBLIC_DEMO, **gk.info()}


def _pacs_up() -> bool:
    if not ORTHANC_URL:
        return False
    try:
        urllib.request.urlopen(f"{ORTHANC_URL}/system", timeout=0.7)
        return True
    except Exception:  # noqa: BLE001
        return False


@app.get("/api/samples")
def samples():
    return sorted(p.name for p in SAMPLES.glob("*.dcm")) if SAMPLES.exists() else []


@app.post("/api/predict")
async def predict(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        try:
            out.append(gk.predict_dicom(await f.read(), f.filename or "upload.dcm"))
        except Exception as e:  # noqa: BLE001
            out.append({"file": f.filename, "error": f"Could not read this file as DICOM ({type(e).__name__})"})
    if PUBLIC_DEMO:  # nothing about uploaded files is kept on a public server
        for r in out:
            r.pop("patient_id", None)
    else:
        _log("predict", out)
    return out


@app.post("/api/predict-sample/{name}")
def predict_sample(name: str):
    path = (SAMPLES / name).resolve()
    if path.parent != SAMPLES.resolve() or not path.exists():
        raise HTTPException(404, "No such sample")
    r = gk.predict_dicom(str(path), name)
    _log("predict", [r])
    return r


@app.get("/api/report")
def report():
    out = {}
    for name in ("xray", "ct", "mri"):
        m = REPORTS / f"metrics_{name}.json"
        if not m.exists():
            continue
        d = json.load(open(m))
        meta = REPORTS / f"metadata_{name}.json"
        out[name] = {k: d.get(k) for k in ("n", "unit", "macro_f1", "accuracy", "ece_before_scaling", "ece_after_scaling",
                                            "temperature", "abstain", "header_audit", "most_confused", "classes", "ci")}
        out[name]["per_class"] = {c: {"f1": v["f1-score"], "precision": v["precision"], "recall": v["recall"],
                                      "support": v["support"]} for c, v in d.get("per_class", {}).items()}
        out[name]["metadata"] = json.load(open(meta)) if meta.exists() else None
        figs = [(f"confusion_{name}.png", "Confusion matrix on the test set: rows are the truth, columns the prediction"),
                (f"failures_{name}.png", "Every mistake, with the model's confidence: mostly mixed-region images"),
                (f"reliability_{name}.png", "Calibration: after temperature scaling, a stated confidence matches real accuracy"),
                (f"coverage_{name}.png", "Abstain trade-off: accuracy of auto-routed studies against the share auto-routed"),
                (f"gradcam_{name}.png", "Grad-CAM on unseen patients: where the model looks (red titles are mistakes)"),
                (f"learning_curve_{name}.png", "Learning curve: validation score levels off, early stopping keeps the best epoch"),
                (f"stress_{name}_before.png", "Stress test, first model: images altered to imitate other scanners"),
                (f"stress_{name}.png", "Stress test, final model: robust training and averaging fixed the weak spots")]
        out[name]["plots"] = [{"file": f, "caption": c} for f, c in figs if (REPORTS / f).exists()]
        for key, fname in (("overfit", f"overfit_{name}.json"), ("stress", f"stress_{name}.json"), ("stress_before", f"stress_{name}_before.json")):
            f = REPORTS / fname
            out[name][key] = json.load(open(f)) if f.exists() else None
    return out


class AuditIn(BaseModel):
    file: str
    prediction: str | None = None
    header: str | None = None
    verdict: str | None = None
    action: str  # "approve" or "override"
    corrected_label: str | None = None


@app.post("/api/audit")
def audit(entry: AuditIn):
    _log("decision", entry.model_dump())
    return {"saved": True}


@app.get("/api/audit")
def audit_list():
    path = LOGS / "audit.jsonl"
    if not path.exists():
        return []
    lines = path.read_text().splitlines()[-50:]
    return [json.loads(x) for x in reversed(lines)]


@app.get("/api/pacs")
def pacs():
    """Pull every instance stored in Orthanc and run the gatekeeper on it (cached by instance id)."""
    if not ORTHANC_URL:
        raise HTTPException(400, "PACS not configured (start with: docker compose --profile pacs up)")
    try:
        ids = json.load(urllib.request.urlopen(f"{ORTHANC_URL}/instances", timeout=5))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Orthanc not reachable: {type(e).__name__}") from e
    out = []
    for i in ids[:200]:
        if i not in _pacs_cache:
            data = urllib.request.urlopen(f"{ORTHANC_URL}/instances/{i}/file", timeout=30).read()
            _pacs_cache[i] = gk.predict_dicom(data, f"PACS {i[:8]}")
        out.append(_pacs_cache[i])
    return out


def _log(kind: str, payload) -> None:
    rows = payload if isinstance(payload, list) else [payload]
    with open(LOGS / "audit.jsonl", "a") as fh:
        for r in rows:
            r = {k: v for k, v in r.items() if k not in ("preview", "heatmap")}
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": kind, **r}) + "\n")


if REPORTS.exists():
    app.mount("/reports", StaticFiles(directory=REPORTS), name="reports")


@app.get("/")
def index():
    return FileResponse(UI / "index.html")
