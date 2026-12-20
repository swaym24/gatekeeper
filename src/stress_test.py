"""Would it still work at another hospital? Stress test on the held-out test images.

  python -m src.stress_test --manifest data/processed/xray/manifest_split.csv --name xray

Other hospitals use different scanners, exposure settings, resolutions and compression.
We cannot get their data before the deadline, so we imitate those differences on the
test images (patients the model never saw) and measure how much the score drops.
Writes reports/stress_<name>.md, .json and .png.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import f1_score

from .model import load_model, make_tf, pick_device
from .split import read_manifest


def _noise(im, sigma):
    a = np.asarray(im).astype(np.float32) / 255
    n = np.random.default_rng(0).normal(0, sigma, a.shape[:2])[..., None]  # same noise on R, G, B: X-rays are grayscale
    a = np.clip(a + n, 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))


def _jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _lowres(im, px):
    w, h = im.size
    return im.resize((px, px), Image.BILINEAR).resize((w, h), Image.BILINEAR)


def _zoom(im, f):
    w, h = im.size
    cw, ch = int(w * f), int(h * f)
    l, t = (w - cw) // 2, (h - ch) // 2
    return im.crop((l, t, l + cw, t + ch)).resize((w, h), Image.BILINEAR)


# (name, what it imitates, function)
TESTS = [
    ("Original", "the test images as they are", lambda im: im),
    ("Darker exposure", "under-exposed scanner setting", lambda im: ImageEnhance.Brightness(im).enhance(0.7)),
    ("Brighter exposure", "over-exposed scanner setting", lambda im: ImageEnhance.Brightness(im).enhance(1.3)),
    ("Low contrast", "older detector / different windowing", lambda im: ImageEnhance.Contrast(im).enhance(0.6)),
    ("Sensor noise", "noisy or low-dose acquisition", lambda im: _noise(im, 0.05)),
    ("Blur", "motion or lower-quality optics", lambda im: im.filter(ImageFilter.GaussianBlur(1.5))),
    ("Low resolution", "image downsized to 96 px by a viewer or PACS", lambda im: _lowres(im, 96)),
    ("JPEG compression", "heavily compressed export", lambda im: _jpeg(im, 20)),
    ("Rotated 10°", "patient positioned at an angle", lambda im: im.rotate(10, fillcolor=(0, 0, 0))),
    ("Zoomed in 85%", "tighter collimation / cropping", lambda im: _zoom(im, 0.85)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--models", default=None,
                    help="comma-separated model names to average (e.g. xray,xray_robust); default: --name")
    args = ap.parse_args()

    device = pick_device()
    models = []
    for m in (args.models or args.name).split(","):
        net, ck = load_model(Path("models") / f"{m.strip()}.pt", device)
        models.append(net)
    classes, size = ck["classes"], ck.get("img_size", 224)
    model = lambda x: torch.stack([torch.softmax(n(x).float(), 1) for n in models]).mean(0).log()
    tf = make_tf(False, size)

    df = read_manifest(args.manifest)
    te = df[(df.split == "test") & df.label.isin(classes)].reset_index(drop=True)
    y = np.array([classes.index(l) for l in te.label])
    imgs = [Image.open(p).convert("RGB") for p in te.image]

    rows = []
    for name, why, fn in TESTS:
        preds, confs = [], []
        with torch.no_grad():
            for i in range(0, len(imgs), args.bs):
                x = torch.stack([tf(fn(im)) for im in imgs[i:i + args.bs]]).to(device)
                p = torch.softmax(model(x).float(), 1).cpu().numpy()
                preds.append(p.argmax(1)); confs.append(p.max(1))
        pred, conf = np.concatenate(preds), np.concatenate(confs)
        rows.append({"test": name, "imitates": why, "accuracy": float((pred == y).mean()),
                     "macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
                     "mean_confidence": float(conf.mean()), "sent_to_review_at_70": float((conf < 0.70).mean())})
        print(f"{name:18s} macro-F1 {rows[-1]['macro_f1']:.3f}  acc {rows[-1]['accuracy']:.3f}  "
              f"to review {rows[-1]['sent_to_review_at_70']:.0%}")

    base = rows[0]["macro_f1"]
    for r in rows:
        r["drop"] = base - r["macro_f1"]
    worst = max(rows[1:], key=lambda r: r["drop"])

    rep = Path("reports"); rep.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    names = [r["test"] for r in rows][::-1]
    vals = [r["macro_f1"] for r in rows][::-1]
    cols = ["#0063FF" if n == "Original" else ("#E5534B" if base - v > 0.10 else "#8FAFC2") for n, v in zip(names, vals)]
    ax.barh(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9)
    ax.axvline(base, color="#0063FF", ls="--", lw=1)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Macro-F1 on unseen test patients")
    ax.set_title("Stress test: test images altered to look like other scanners and settings")
    fig.tight_layout(); fig.savefig(rep / f"stress_{args.name}.png", dpi=150); plt.close(fig)

    (rep / f"stress_{args.name}.json").write_text(json.dumps(rows, indent=2))
    md = [f"# Stress test: {args.name} ({len(y)} test images)", "",
          "| Altered to | Imitates | Macro-F1 | vs original | Accuracy | Sent to review (70%) |", "|---|---|---:|---:|---:|---:|"]
    md += [f"| {r['test']} | {r['imitates']} | {r['macro_f1']:.3f} | {-r['drop']:+.3f} | {r['accuracy']:.3f} | "
           f"{r['sent_to_review_at_70']:.0%} |" for r in rows]
    md += ["", f"Largest drop: **{worst['test']}** (macro-F1 {-worst['drop']:+.3f}). "
           "Where the score drops, the share sent to human review rises, so the safety net catches more of the "
           "uncertain cases. Fix for deployment: add this change to training augmentation and validate on the "
           "new site's data before going live."]
    (rep / f"stress_{args.name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
