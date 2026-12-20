"""Combine trained models into one: models/<name>.pt then averages their probabilities.

  python -m src.ensemble --name xray --members xray_base,xray_robust

The ensemble file only lists its members, so keep the member .pt files next to it.
Everything that loads models/<name>.pt (evaluate, explain, stress_test, the app) uses the ensemble.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--members", required=True, help="comma-separated model names in models/")
    args = ap.parse_args()
    names = [m.strip() for m in args.members.split(",") if m.strip()]
    if args.name in names:
        raise SystemExit(f"--name {args.name} is also a member: rename that model first (e.g. to {args.name}_base).")
    classes = None
    for n in names:
        _, ck = load_model(Path("models") / f"{n}.pt")
        if classes is not None and ck["classes"] != classes:
            raise SystemExit(f"{n} has different classes; members must match.")
        classes, size, arch = ck["classes"], ck.get("img_size", 224), ck.get("arch")
    torch.save({"ensemble": names, "classes": classes, "img_size": size, "arch": arch},
               Path("models") / f"{args.name}.pt")
    print(f"models/{args.name}.pt = average of {', '.join(names)}  ({len(classes)} classes)")


if __name__ == "__main__":
    main()
