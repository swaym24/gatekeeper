"""Convert the trained PyTorch models to ONNX so the web app can run without PyTorch.

  python scripts/export_onnx.py                 # models/xray.pt -> models/xray_base.onnx, models/xray_robust.onnx, models/xray.onnx.json

Each member model gets two outputs: its logits and the last feature map (the layer Grad-CAM uses).
The classifier weights are stored in the JSON, so the heatmap can be computed with numpy alone.
Run this once after training (needs torch + onnx, i.e. requirements.txt). The API then loads the
.onnx files with onnxruntime and uses about a fifth of the memory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model import build_model  # noqa: E402


class WithFeatures(nn.Module):
    """timm EfficientNet: features (after bn2 + activation) -> global average pool -> classifier."""
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.forward_features(x)
        return self.m.forward_head(f), f


def export(models_dir: Path, name: str) -> None:
    ck = torch.load(models_dir / f"{name}.pt", map_location="cpu", weights_only=False)
    members = ck.get("ensemble") or [name]
    meta = {"name": name, "classes": ck["classes"], "img_size": ck.get("img_size", 224),
            "ensemble": ck.get("ensemble"), "members": []}
    for mem in members:
        sub = torch.load(models_dir / f"{mem}.pt", map_location="cpu", weights_only=False)
        m = build_model(len(sub["classes"]), sub["arch"], pretrained=False)
        m.load_state_dict(sub["state_dict"])
        m.eval()
        size = sub.get("img_size", 224)
        out = models_dir / f"{mem}.onnx"
        torch.onnx.export(WithFeatures(m), torch.zeros(1, 3, size, size), str(out), dynamo=False,
                          input_names=["image"], output_names=["logits", "features"], opset_version=17)
        cls = m.get_classifier()
        meta["members"].append({"file": out.name, "fc_weight": cls.weight.detach().tolist(),
                                "fc_bias": cls.bias.detach().tolist()})
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    (models_dir / f"{name}.onnx.json").write_text(json.dumps(meta))
    print(f"wrote {models_dir / f'{name}.onnx.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--names", default="xray", help="comma-separated, e.g. xray,ct,mri")
    a = ap.parse_args()
    for n in a.names.split(","):
        if (Path(a.models) / f"{n}.pt").exists():
            export(Path(a.models), n)
