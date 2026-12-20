"""API tests with a tiny untrained model: checks wiring and verdict rules, not accuracy."""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.inference import decide
from src.model import build_model
from tests.test_pipeline import write_dicom

ROOT = Path(__file__).resolve().parent.parent


def test_verdict_rules():
    assert decide("Knee", 0.95, "Chest", 0.7)[0] == "mismatch"
    assert decide("Knee", 0.95, "Knee", 0.7)[0] == "verified"
    assert decide("Knee", 0.95, None, 0.7)[0] == "header_missing"
    assert decide("Knee", 0.50, "Chest", 0.7)[0] == "review"  # not confident: never claim a mismatch


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient
    root = tmp_path_factory.mktemp("app")
    (root / "models").mkdir()
    (root / "samples").mkdir()
    (root / "ui").symlink_to(ROOT / "ui")
    classes = ["Chest", "Hand", "Knee", "Other"]
    m = build_model(len(classes), "efficientnet_b0", pretrained=False)
    torch.save({"state_dict": m.state_dict(), "classes": classes, "arch": "efficientnet_b0", "img_size": 224},
               root / "models" / "xray.pt")
    write_dicom(root / "samples" / "study_01.dcm", np.random.randint(0, 4000, (64, 48), dtype=np.uint16),
                BodyPartExamined="CHEST")
    os.environ.update(APP_ROOT=str(root), FORCE_CPU="1")
    sys.modules.pop("api.main", None)
    app = importlib.import_module("api.main").app
    return TestClient(app)


def test_health_and_page(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["models"]["xray"]["classes"]
    assert client.get("/").status_code == 200


def test_predict_sample_and_upload(client):
    assert client.get("/api/samples").json() == ["study_01.dcm"]
    r = client.post("/api/predict-sample/study_01.dcm").json()
    assert r["verdict"] in {"verified", "mismatch", "review", "header_missing"}
    assert r["header_class"] == "Chest" and len(r["top3"]) == 3 and r["preview"].startswith("data:image/png")
    files = [("files", ("a.dcm", open(Path(os.environ["APP_ROOT"]) / "samples" / "study_01.dcm", "rb"))),
             ("files", ("notes.txt", b"not a dicom"))]
    out = client.post("/api/predict", files=files).json()
    assert "verdict" in out[0] and "error" in out[1]


def test_bad_sample_name_and_audit(client):
    assert client.post("/api/predict-sample/..%2Fmodels%2Fxray.pt").status_code == 404
    assert client.post("/api/audit", json={"file": "x.dcm", "prediction": "Knee", "action": "approve"}).json()["saved"]
    assert any(e.get("event") == "decision" for e in client.get("/api/audit").json())
