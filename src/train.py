"""Train one body-part classifier per modality.

  python -m src.train --manifest data/processed/xray/manifest_split.csv --name xray

Against memorising/overfitting: ImageNet-pretrained small backbone, dropout, weight decay,
label smoothing, augmentation, class-weighted loss, early stopping on validation macro-F1,
patient-level split (src/split.py). The model sees pixels only, never header fields.
Runs on NVIDIA (cuda), Apple Silicon (mps) or CPU, picked automatically.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple GPU: fall back to CPU for any missing op

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from .model import build_model, make_tf, pick_device  # noqa: F401  (re-exported for evaluate.py)



def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


class ManifestDS(Dataset):
    def __init__(self, df: pd.DataFrame, classes: list[str], train: bool, size: int = 224, robust: bool = False):
        self.paths = df["image"].tolist()
        self.labels = [classes.index(l) for l in df["label"]]
        self.tf = make_tf(train, size, robust)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patience", type=int, default=4, help="stop after this many epochs without val improvement")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--robust", action="store_true",
                    help="also train on blur, low resolution, JPEG and noise (imitates other hospitals' scanners)")
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only; real runs use pretrained weights")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    df = pd.read_csv(args.manifest, dtype={"series": str, "patient": str})
    classes = sorted(df["label"].unique().tolist())
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print(f"device={device}  classes={classes}\ntrain={len(tr)}  val={len(va)}  arch={args.arch}  seed={args.seed}")
    if device == "cpu":
        print("Note: no GPU found, training on CPU will be slow.")

    g = torch.Generator()
    g.manual_seed(args.seed)
    keep_alive = args.workers > 0
    dl_tr = DataLoader(ManifestDS(tr, classes, True, args.img_size, args.robust), args.bs, shuffle=True, num_workers=args.workers,
                       drop_last=len(tr) > args.bs, generator=g, worker_init_fn=_seed_worker, persistent_workers=keep_alive)
    dl_va = DataLoader(ManifestDS(va, classes, False, args.img_size), args.bs * 2, num_workers=args.workers,
                       persistent_workers=keep_alive)

    # Inverse-frequency class weights (clipped to 0.5-5) so small classes count in the loss.
    counts = np.maximum(tr["label"].value_counts().reindex(classes).fillna(0).values.astype(float), 1)
    w = np.clip(counts.sum() / (len(classes) * counts), 0.5, 5.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device), label_smoothing=0.05)

    model = build_model(len(classes), args.arch, not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * max(len(dl_tr), 1))

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    best_f1, best_epoch, bad, hist, t_start = -1.0, -1, 0, [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        logits, ys = predict_logits(model, dl_va, device)
        preds = logits.argmax(1)
        f1 = float(f1_score(ys, preds, average="macro", labels=np.unique(ys), zero_division=0))
        acc = float((preds == ys).mean())
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_macro_f1": f1, "val_acc": acc, "sec": time.time() - t0})
        mark = ""
        if f1 > best_f1:
            best_f1, best_epoch, bad, mark = f1, ep, 0, "  <- best, saved"
            torch.save({"state_dict": model.state_dict(), "classes": classes, "arch": args.arch, "img_size": args.img_size, "robust": args.robust,
                        "class_weights": w.tolist(), "seed": args.seed, "epoch": ep, "manifest": args.manifest},
                       f"models/{args.name}.pt")
        else:
            bad += 1
        print(f"epoch {ep:2d}/{args.epochs}  loss {hist[-1]['train_loss']:.3f}  val macro-F1 {f1:.3f}  val acc {acc:.3f}  "
              f"({hist[-1]['sec']:.0f}s){mark}")
        if bad >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs")
            break

    json.dump({"best_val_macro_f1": best_f1, "best_epoch": best_epoch, "classes": classes, "device": device,
               "minutes": (time.time() - t_start) / 60, "config": vars(args), "history": hist},
              open(f"reports/train_{args.name}.json", "w"), indent=2)
    print(f"\nbest val macro-F1 {best_f1:.3f} at epoch {best_epoch} -> models/{args.name}.pt "
          f"({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
