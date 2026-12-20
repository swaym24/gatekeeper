"""Metadata feature engineering + comparison with the image model (PDF step 3).

  python -m src.metadata_model --manifest data/processed/xray/manifest_split.csv --name xray
  (run after src.evaluate, so the image model's test predictions exist)

Three header-only models, trained on the train split and scored on the same test set as the image model:
  technical  image size, aspect ratio, pixel spacing, slice thickness, photometric, view, manufacturer, sex
  text       BodyPartExamined + Series/Study description + protocol, as character n-grams
  full       technical + text
Then image + metadata fused (average of probabilities). Writes reports/metadata_<name>.json/.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Rows", "Columns", "aspect", "PixelSpacing", "SliceThickness"]
CATEGORICAL = ["PhotometricInterpretation", "ViewPosition", "Manufacturer", "PatientSex"]
TEXT_FIELDS = ["BodyPartExamined", "SeriesDescription", "StudyDescription", "ProtocolName"]


def unit_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["aspect"] = df["Rows"] / df["Columns"]
    if "slice_idx" in df and df["slice_idx"].notna().any():
        df = df.sort_values("slice_idx").groupby("series", as_index=False).first()
        df["unit"] = df["series"].astype(str)
    else:
        df["unit"] = df["image"].astype(str)
    present = [c for c in TEXT_FIELDS if c in df]
    df["text"] = df[present].astype(object).fillna("").astype(str).agg(" ".join, axis=1).str.upper().str.strip() if present else ""
    for c in CATEGORICAL:
        if c in df:
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def build(variant: str, train: pd.DataFrame) -> Pipeline | None:
    parts = []
    if variant in ("technical", "full"):
        num = [c for c in NUMERIC if c in train and train[c].notna().any()]
        cat = [c for c in CATEGORICAL if c in train and train[c].notna().any()]
        if num:
            parts.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num))
        if cat:
            parts.append(("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                               OneHotEncoder(handle_unknown="ignore")), cat))
    if variant in ("text", "full") and (train["text"].str.len() > 0).any():
        parts.append(("text", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2), "text"))
    if not parts or (variant == "text" and len(parts) == 0):
        return None
    return Pipeline([("features", ColumnTransformer(parts)),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])


def full_proba(pipe: Pipeline, X: pd.DataFrame, classes: list[str]) -> np.ndarray:
    p = pipe.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    for k, c in enumerate(pipe.classes_):
        out[:, classes.index(c)] = p[:, k]
    return out


def score(y: np.ndarray, P: np.ndarray) -> dict:
    pred = P.argmax(1)
    return {"macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
            "accuracy": float((pred == y).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.manifest, dtype={"series": str, "patient": str})
    classes = sorted(df["label"].unique().tolist())
    tr, te = unit_table(df[df.split == "train"]), unit_table(df[df.split == "test"])
    y = te["label"].map(classes.index).values

    results, probs = {}, {}
    for variant in ("technical", "text", "full"):
        pipe = build(variant, tr)
        if pipe is None:
            results[variant] = {"skipped": "no usable header fields"}
            continue
        try:
            pipe.fit(tr, tr["label"])
        except ValueError as e:  # e.g. every description empty
            results[variant] = {"skipped": str(e)[:120]}
            continue
        probs[variant] = full_proba(pipe, te, classes)
        results[variant] = score(y, probs[variant])

    img_path = Path("reports") / f"preds_{args.name}_test.csv"
    if img_path.exists():
        img = pd.read_csv(img_path, dtype={"unit": str}).set_index("unit")
        missing = set(te["unit"]) - set(img.index)
        if missing:
            print(f"WARNING: {len(missing)} test cases have no image prediction; re-run src.evaluate.")
        else:
            P_img = img.loc[te["unit"], [f"prob_{c}" for c in classes]].values
            results["image"] = score(y, P_img)
            for variant, P in probs.items():
                results[f"image+{variant}"] = score(y, (P_img + P) / 2)
    else:
        print(f"No {img_path}: run src.evaluate first to compare with the image model.")

    labels = {"image": "Image model (pixels only)", "technical": "Header: technical fields",
              "text": "Header: body-part and description text", "full": "Header: all fields",
              "image+technical": "Image + technical header", "image+text": "Image + header text",
              "image+full": "Image + all header fields"}
    lines = [f"# Metadata vs image: {args.name} (test set, {len(te)} cases)", "",
             "| Model | Macro-F1 | Accuracy |", "| --- | --- | --- |"]
    for k in ("image", "technical", "text", "full", "image+technical", "image+text", "image+full"):
        if k in results:
            r = results[k]
            lines.append(f"| {labels[k]} | {r['macro_f1']:.3f} | {r['accuracy']:.3f} |" if "macro_f1" in r
                         else f"| {labels[k]} | skipped: {r['skipped']} | |")
    Path("reports").mkdir(exist_ok=True)
    (Path("reports") / f"metadata_{args.name}.md").write_text("\n".join(lines))
    json.dump(results, open(Path("reports") / f"metadata_{args.name}.json", "w"), indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
