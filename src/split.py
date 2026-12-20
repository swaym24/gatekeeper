"""Near-duplicate removal + patient-level stratified split.

  python -m src.split --manifest data/processed/xray/manifest.csv

Writes manifest_split.csv (adds `group` and `split`), reports/dedup_<name>.json, reports/split_<name>.json.
Images are grouped if they share a PatientID OR a StudyInstanceUID, so one person can never be
in two splits even when IDs are anonymised inconsistently.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

HAMMING_MAX = 4  # out of 64 bits: near-identical images only
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def read_manifest(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"series": str, "patient": str, "group": str, "StudyInstanceUID": str})


def phash_bytes(paths) -> np.ndarray:
    return np.stack([np.packbits(imagehash.phash(Image.open(p).convert("L")).hash.flatten())
                     for p in tqdm(list(paths), desc="phash")])


def dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop images within HAMMING_MAX of an earlier one. Slices of the same series are exempt."""
    df = df.reset_index(drop=True)
    H = phash_bytes(df["image"])
    series = df["series"].astype(str).values
    patient = df["patient"].astype(str).values
    removed = np.zeros(len(df), bool)
    log = []
    for i in range(len(df) - 1):
        if removed[i]:
            continue
        j = np.arange(i + 1, len(df))
        d = _POPCOUNT[H[i] ^ H[j]].sum(1)
        for h, dist in zip(j[(d <= HAMMING_MAX) & ~removed[j] & (series[j] != series[i])],
                           d[(d <= HAMMING_MAX) & ~removed[j] & (series[j] != series[i])]):
            removed[h] = True
            log.append({"image": df.at[h, "image"], "duplicate_of": df.at[i, "image"],
                        "hamming": int(dist), "same_patient": bool(patient[h] == patient[i])})
    info = {"checked": int(len(df)), "removed": int(removed.sum()),
            "removed_cross_patient": int(sum(not r["same_patient"] for r in log)),
            "hamming_threshold": HAMMING_MAX, "examples": log[:30]}
    return df[~removed].reset_index(drop=True), info


def build_groups(df: pd.DataFrame) -> pd.Series:
    """Union-find over PatientID and StudyInstanceUID: linked images share one group."""
    parent: dict[str, str] = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_keys = []
    studies = df["StudyInstanceUID"] if "StudyInstanceUID" in df else pd.Series([None] * len(df), index=df.index)
    for pid, st in zip(df["patient"].astype(str), studies):
        keys = [f"p:{pid}"] + ([f"s:{st}"] if isinstance(st, str) and st else [])
        for k in keys:
            parent.setdefault(k, k)
        for k in keys[1:]:
            ra, rb = find(keys[0]), find(k)
            if ra != rb:
                parent[rb] = ra
        first_keys.append(keys[0])
    return pd.Series([find(k) for k in first_keys], index=df.index)


def patient_split(df: pd.DataFrame, seed: int, val_frac=0.15, test_frac=0.15) -> pd.DataFrame:
    """Stratified by label, grouped by person: a group is never in two splits."""
    df = df.copy().reset_index(drop=True)
    if "group" not in df:
        df["group"] = build_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=round(1 / test_frac), shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(df, df["label"], df["group"]))
    rest = df.iloc[rest_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=round((1 - test_frac) / val_frac), shuffle=True, random_state=seed)
    _, va_i = next(sgkf2.split(rest, rest["label"], rest["group"]))
    df["split"] = "train"
    df.loc[df.index[test_idx], "split"] = "test"
    df.loc[rest.index[va_i], "split"] = "val"
    return df


def assert_no_leakage(df: pd.DataFrame) -> None:
    for col in ("group", "patient", "StudyInstanceUID"):
        if col not in df:
            continue
        sets = df.dropna(subset=[col]).groupby("split")[col].apply(set)
        names = list(sets.index)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                overlap = sets[a] & sets[b]
                assert not overlap, f"LEAKAGE: {col} shared by {a} and {b}: {sorted(overlap)[:5]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-dedup", action="store_true")
    args = ap.parse_args()
    mp = Path(args.manifest)
    name = mp.parent.name
    df = read_manifest(mp)
    Path("reports").mkdir(exist_ok=True)
    if not args.no_dedup:
        df, info = dedup(df)
        json.dump(info, open(f"reports/dedup_{name}.json", "w"), indent=2)
        print(f"near-duplicates removed: {info['removed']} (across different patients: {info['removed_cross_patient']})")
    df = patient_split(df, args.seed)
    assert_no_leakage(df)
    out = mp.with_name("manifest_split.csv")
    df.to_csv(out, index=False)

    table = df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(columns=["train", "val", "test"], fill_value=0)
    print(table)
    groups = df.groupby("split")["group"].nunique().to_dict()
    print(f"people/groups per split: {groups}")
    missing = [c for c in table.index if table.loc[c, "test"] == 0 or table.loc[c, "val"] == 0]
    if missing:
        print(f"WARNING: no val or test examples for {missing}; these classes are too small to evaluate.")
    json.dump({"seed": args.seed, "counts": table.to_dict(), "groups": groups, "rows": int(len(df))},
              open(f"reports/split_{name}.json", "w"), indent=2)
    print(f"-> {out}  (no leakage: checked group, patient and study)")


if __name__ == "__main__":
    main()
