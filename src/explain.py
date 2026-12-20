"""Is the model learning anatomy, or memorising? Three checks for the report and slides.

  python -m src.explain --manifest data/processed/xray/manifest_split.csv --name xray

Writes to reports/:
  overfit_<name>.md / .json   train vs validation vs test scores. A memorising model scores
                              near 100% on train and much lower on test; a small gap means it generalises.
  learning_curve_<name>.png   training loss and validation macro-F1 per epoch, best epoch marked
  gradcam_<name>.png          heatmaps of where the model looks, on test images it never saw
                              (correct and wrong). Heat on the bones = anatomy; heat on corners,
                              text or markers = a shortcut.
  The md also reports how much of the heat falls in the outer border of the image, where the
  hospital's L/R markers and labels sit. A low share means the model is not relying on them.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .model import gradcam, load_model, make_tf, pick_device
from .split import read_manifest
from .train import ManifestDS, predict_logits

BORDER = 0.12  # outer 12 % of each side counts as "border"


def scores(logits: np.ndarray, y: np.ndarray) -> dict:
    p = torch.softmax(torch.from_numpy(logits), 1).numpy()
    pred = p.argmax(1)
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
            "mean_confidence": float(p.max(1).mean())}


def border_share(cam: np.ndarray) -> float:
    h, w = cam.shape
    b = int(round(BORDER * h))
    inner = cam[b:h - b, b:w - b].sum()
    return float(1 - inner / (cam.sum() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--per-class", type=int, default=2, help="correct test examples shown per class")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    rep = Path("reports"); rep.mkdir(exist_ok=True)
    device = pick_device()
    model, ck = load_model(Path("models") / f"{args.name}.pt", device)
    classes, size = ck["classes"], ck.get("img_size", 224)

    df = read_manifest(args.manifest)
    df = df[df.label.isin(classes)]

    # 1. train / val / test gap (train scored WITHOUT augmentation, same as test)
    res, test_logits = {}, None
    for split in ["train", "val", "test"]:
        part = df[df.split == split].reset_index(drop=True)
        if part.empty:
            continue
        dl = DataLoader(ManifestDS(part, classes, train=False, size=size), batch_size=args.bs, num_workers=0)
        lg, y = predict_logits(model, dl, device)
        res[split] = scores(lg, y)
        if split == "test":
            test_logits, test_y, test_df = lg, y, part
    gap = res["train"]["macro_f1"] - res["test"]["macro_f1"] if {"train", "test"} <= res.keys() else None
    verdict = ("small gap: the model generalises to new patients" if gap is not None and gap < 0.05 else
               "moderate gap: some overfitting, but test score is what we report" if gap is not None and gap < 0.12 else
               "large gap: the model is memorising; add augmentation/regularisation")

    # 2. learning curve
    tj = rep / f"train_{args.name}.json"
    if tj.exists():
        t = json.loads(tj.read_text())
        hist = pd.DataFrame(t["history"])
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(hist.epoch, hist.train_loss, "o-", color="#8FAFC2", label="Training loss")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Training loss")
        ax2 = ax1.twinx()
        ax2.plot(hist.epoch, hist.val_macro_f1, "o-", color="#0063FF", label="Validation macro-F1")
        ax2.axvline(t["best_epoch"], color="#A63AB3", ls="--", lw=1)
        ax2.text(t["best_epoch"], 0.02, f" saved model (epoch {t['best_epoch']})", color="#A63AB3", fontsize=9)
        ax2.set_ylabel("Validation macro-F1"); ax2.set_ylim(0, 1)
        fig.legend(loc="center right", bbox_to_anchor=(0.88, 0.45), frameon=False)
        ax1.set_title("Training loss falls; validation score levels off and early stopping keeps the best")
        fig.tight_layout(); fig.savefig(rep / f"learning_curve_{args.name}.png", dpi=150); plt.close(fig)

    # 3. Grad-CAM on test images: best correct per class + every mistake (up to 8)
    p = torch.softmax(torch.from_numpy(test_logits), 1).numpy()
    pred, conf = p.argmax(1), p.max(1)
    picks = []
    for c in range(len(classes)):
        idx = np.where((test_y == c) & (pred == c))[0]
        picks += [(i, "correct") for i in idx[np.argsort(-conf[idx])][:args.per_class]]
    wrong = np.where(pred != test_y)[0]
    picks += [(i, "wrong") for i in wrong[np.argsort(-conf[wrong])][:8]]

    tf = make_tf(False, size)
    shares_all = []
    cams = []
    for i, kind in picks:
        img = Image.open(test_df.image[i]).convert("RGB")
        x = tf(img).unsqueeze(0).to(device).requires_grad_(True)
        cam = gradcam(model, x, int(pred[i]))
        cams.append((img.resize((size, size)), cam, i, kind))
    # border share over ALL test images (not just the shown ones) for an honest number
    for i in range(len(test_df)):
        x = tf(Image.open(test_df.image[i]).convert("RGB")).unsqueeze(0).to(device).requires_grad_(True)
        shares_all.append(border_share(gradcam(model, x, int(pred[i]))))
    border_mean = float(np.mean(shares_all))
    border_area = 1 - (1 - 2 * BORDER) ** 2

    cols = 6
    rows = int(np.ceil(len(cams) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.9))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (img, cam, i, kind) in zip(np.ravel(axes), cams):
        ax.imshow(np.asarray(img)[..., 0], cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.38)
        t = f"true {classes[test_y[i]]}\npred {classes[pred[i]]} {conf[i]:.0%}"
        ax.set_title(t, fontsize=8, color="#B3261E" if kind == "wrong" else "black")
    fig.suptitle("Where the model looks (Grad-CAM, unseen test patients). Red titles are mistakes.", fontsize=11)
    fig.tight_layout(); fig.savefig(rep / f"gradcam_{args.name}.png", dpi=130); plt.close(fig)

    out = {"scores": res, "train_minus_test_macro_f1": gap, "verdict": verdict,
           "gradcam_border_share_mean": border_mean, "border_area_share": border_area, "n_gradcam": len(shares_all)}
    (rep / f"overfit_{args.name}.json").write_text(json.dumps(out, indent=2))
    lines = [f"# Memorising check: {args.name}", "",
             "| Split | Images | Accuracy | Macro-F1 | Mean confidence |", "|---|---:|---:|---:|---:|"]
    for s, r in res.items():
        lines.append(f"| {s} | {r['n']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['mean_confidence']:.2f} |")
    lines += ["", f"**Train minus test macro-F1: {gap:+.3f}**, {verdict}.", "",
              f"Grad-CAM: on average {border_mean:.0%} of the model's attention falls in the outer "
              f"{BORDER:.0%} border, which is {border_area:.0%} of the image area"
              f" ({'less than' if border_mean < border_area else 'more than'} an even spread). "
              + ("The model looks mainly at the anatomy, not at corner markers or labels."
                 if border_mean < border_area else
                 "Check gradcam image: the model may be using markers or edges."), "",
             f"Images: learning_curve_{args.name}.png, gradcam_{args.name}.png"]
    (rep / f"overfit_{args.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
