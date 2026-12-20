"""Exploratory data analysis (PDF step 2), run after the split and BEFORE training.

  python -m src.eda --manifest data/processed/xray/manifest_split.csv --name xray

Writes reports/eda_<name>/:
  class_counts.png/.csv     distribution of body parts per split, imbalance ratio
  montage.png               8 random images per class: LOOK AT THIS to catch label-mapping errors
  label_mapping.csv         fine dataset label -> our class (proves the mapping)
  header_completeness.csv   how often each DICOM field is filled
  header_vs_label.csv       what BodyPartExamined says vs the true label (metadata reliability)
  image_geometry.png        image sizes and pixel spacing per class
  summary.md                the numbers for the slides
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .dicom_io import HEADER_FIELDS
from .labels import header_to_class
from .split import read_manifest


def montage(df: pd.DataFrame, classes: list[str], path: Path, per_class: int = 8, thumb: int = 112, seed: int = 0):
    label_w = 120
    canvas = Image.new("RGB", (label_w + per_class * thumb, len(classes) * thumb), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for r, c in enumerate(classes):
        sub = df[df["label"] == c]
        draw.text((6, r * thumb + thumb // 2 - 8), f"{c}\n(n={len(sub)})", fill="black", font=font)
        for k, p in enumerate(sub.sample(min(per_class, len(sub)), random_state=seed)["image"]):
            im = Image.open(p).convert("RGB").resize((thumb - 4, thumb - 4))
            canvas.paste(im, (label_w + k * thumb + 2, r * thumb + 2))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    df = read_manifest(args.manifest)
    out = Path("reports") / f"eda_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    unit = "series" if "slice_idx" in df and df["slice_idx"].notna().any() else "image"
    units = df.drop_duplicates("series") if unit == "series" else df
    unit_pl = "series" if unit == "series" else "images"
    classes = units["label"].value_counts().index.tolist()

    # 1. Class distribution and imbalance
    split_col = units["split"] if "split" in units else pd.Series("all", index=units.index)
    counts = pd.crosstab(units["label"], split_col).reindex(classes)
    counts["total"] = counts.sum(1)
    counts.to_csv(out / "class_counts.csv")
    imbalance = counts["total"].max() / max(counts["total"].min(), 1)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(classes) + 1.5))
    left = np.zeros(len(classes))
    for s, color in zip([c for c in ["train", "val", "test", "all"] if c in counts], ["#4C78A8", "#F58518", "#54A24B", "#4C78A8"]):
        ax.barh(classes, counts[s], left=left, label=s, color=color)
        left += counts[s].values
    ax.invert_yaxis()
    ax.set_xlabel(unit_pl)
    ax.set_title(f"{args.name}: {len(units)} {unit_pl}, imbalance {imbalance:.1f}x (largest/smallest)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "class_counts.png", dpi=150)
    plt.close(fig)

    # 2. Montage for a visual label check
    montage(units, classes, out / "montage.png")

    # 3. Fine label -> class mapping (only for datasets with finer labels, e.g. UNIFESP)
    if "fine_label" in units:
        pd.crosstab(units["fine_label"], units["label"]).to_csv(out / "label_mapping.csv")

    # 4. Metadata completeness and reliability
    present = [f for f in HEADER_FIELDS if f in units]
    completeness = pd.Series({f: float(units[f].notna().mean()) for f in present}, name="fraction_filled")
    completeness.to_csv(out / "header_completeness.csv")
    hdr_cls = units["BodyPartExamined"].map(lambda v: header_to_class(v, classes)) if "BodyPartExamined" in units \
        else pd.Series([None] * len(units), index=units.index)
    has_hdr = hdr_cls.notna()
    agree = float((hdr_cls[has_hdr] == units.loc[has_hdr, "label"]).mean()) if has_hdr.any() else float("nan")
    pd.crosstab(units["label"], hdr_cls.fillna("(missing)")).to_csv(out / "header_vs_label.csv")
    raw_values = units["BodyPartExamined"].fillna("(missing)").value_counts().head(30) if "BodyPartExamined" in units else pd.Series(dtype=int)
    raw_values.to_csv(out / "bodypart_raw_values.csv")

    # 5. Geometry
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for c in classes:
        s = units[units["label"] == c]
        axes[0].scatter(s["Columns"], s["Rows"], s=6, alpha=0.5, label=c)
    axes[0].set_xlabel("Columns (px)")
    axes[0].set_ylabel("Rows (px)")
    axes[0].set_title("Original image size")
    axes[0].legend(fontsize=7, markerscale=2)
    if units["PixelSpacing"].notna().any():
        units.boxplot(column="PixelSpacing", by="label", ax=axes[1], rot=45)
        axes[1].set_title("Pixel spacing (mm)")
        fig.suptitle("")
    else:
        axes[1].text(0.5, 0.5, "PixelSpacing missing in all files", ha="center")
        axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(out / "image_geometry.png", dpi=150)
    plt.close(fig)

    lines = [f"# EDA: {args.name}", "",
             f"- {len(units)} {unit_pl} from {units['group'].nunique() if 'group' in units else units['patient'].nunique()} people/groups, {len(classes)} classes",
             f"- Largest class {counts['total'].idxmax()} ({counts['total'].max()}), smallest {counts['total'].idxmin()} ({counts['total'].min()}): imbalance {imbalance:.1f}x",
             (f"- BodyPartExamined filled in {has_hdr.mean():.0%} of {unit_pl}; where filled, it agrees with the true label {agree:.0%} of the time"
              if has_hdr.any() else f"- BodyPartExamined is empty in all {len(units)} {unit_pl}: the header cannot be used to route these studies"),
             f"- Grouping for the split used: {units['group_source'].value_counts().to_dict() if 'group_source' in units else 'n/a'}",
             "", "## Header fields filled", "", "| Field | Filled |", "| --- | --- |"]
    lines += [f"| {k} | {v:.0%} |" for k, v in completeness.items()]
    hdr = "| Class | " + " | ".join(map(str, counts.columns)) + " |"
    lines += ["", "## Class counts", "", hdr, "|" + " --- |" * (len(counts.columns) + 1)]
    lines += [f"| {c} | " + " | ".join(str(int(v)) for v in counts.loc[c]) + " |" for c in counts.index]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:6]))
    print(f"\n-> {out}/  (open montage.png and check every row shows the body part it is labelled as)")


if __name__ == "__main__":
    main()
