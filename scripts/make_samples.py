"""Build the demo studies in samples/ from the held-out TEST split (never seen in training).

  python scripts/make_samples.py                       (X-ray, after preprocess + split)
  python scripts/make_samples.py --manifest data/processed/ct/manifest_split.csv --prefix ct

Creates one study per class, plus two planted cases:
  - a non-chest study whose header is edited to say CHEST  -> should show "Mismatch"
  - a study whose BodyPartExamined is deleted              -> should show "Header missing"
Files get neutral names (study_01.dcm ...) so the worklist doesn't give the answer away;
samples/KEY.md says which is which, for the presenter.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labels import header_to_class  # noqa: E402


def header_value(r, classes) -> str:
    """A BodyPartExamined value that a hospital would write for this study and that maps back to its class."""
    for v in (r.get("fine_label"), r["label"]):
        if isinstance(v, str) and v.strip():
            v = v.strip().upper().replace(" ", "")
            if header_to_class(v, classes) == r["label"]:
                return v
    return str(r["label"]).upper()


def find_dicoms(df: pd.DataFrame, raw: Path) -> pd.Series:
    """Older manifests have no dicom_path. Rebuild it: each PNG is named md5(SOPInstanceUID),
    so index the raw DICOMs by the same hash (from the file name and from the header)."""
    from src.preprocess import _md5, iter_dicoms, norm_uid
    if not raw.exists():
        sys.exit(f"No dicom_path in the manifest and raw folder {raw} not found. Pass --raw <folder>.")
    index = {}
    for p in iter_dicoms(raw):
        index.setdefault(_md5(norm_uid(p.stem)), str(p))
        try:
            uid = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=["SOPInstanceUID"]).get("SOPInstanceUID")
            if uid:
                index.setdefault(_md5(str(uid)), str(p))
        except Exception:
            pass
    by_png = df["image"].map(lambda s: index.get(Path(str(s)).stem))
    for col in ("sop_uid", "SOPInstanceUID"):
        if col in df:
            by_png = by_png.fillna(df[col].map(lambda u: index.get(_md5(norm_uid(u))) if pd.notna(u) else None))
    return by_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/xray/manifest_split.csv")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--prefix", default="study")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--keep-empty", action="store_true",
                    help="leave empty headers empty (default: fill them with the true body part, like a hospital that does)")
    ap.add_argument("--raw", default="data/raw/unifesp", help="raw DICOM folder, used if the manifest lacks dicom_path")
    args = ap.parse_args()
    df = pd.read_csv(args.manifest, dtype={"series": str, "patient": str})
    if "dicom_path" not in df or df["dicom_path"].isna().all():
        df["dicom_path"] = find_dicoms(df, Path(args.raw))
        missing = int(df.loc[df["split"] == "test", "dicom_path"].isna().sum())
        print(f"Matched original DICOMs from {args.raw} ({missing} test images not found)")
        if missing == int((df["split"] == "test").sum()):
            sys.exit("Could not match any test image to a DICOM. Send the output of: head -3 " + args.manifest)
        df = df[df["dicom_path"].notna()]
    te = df[df["split"] == "test"]
    if "slice_idx" in te and te["slice_idx"].notna().any():  # one middle slice per series
        te = te.sort_values("slice_idx").groupby("series").nth(2)
    classes = sorted(df["label"].unique())
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    picks, key = [], []
    for c in classes:
        rows = te[te["label"] == c]
        if rows.empty:
            continue
        ok = rows[rows["BodyPartExamined"].map(lambda v: header_to_class(v, classes) == c)] if "BodyPartExamined" in rows else rows
        r = (ok if len(ok) else rows).sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
        picks.append((r, "as is"))
    used = {p[0]["dicom_path"] for p in picks}
    for target, change in (("Knee", "header set to CHEST"), ("Hand", "header deleted")):
        pool = te[(te["label"] == target) & ~te["dicom_path"].isin(used)]
        if pool.empty:
            pool = te[(te["label"] != "Chest") & ~te["dicom_path"].isin(used)]
        if pool.empty:
            continue
        r = pool.sample(1, random_state=rng.randint(0, 10**6)).iloc[0]
        used.add(r["dicom_path"])
        picks.append((r, change))
    rng.shuffle(picks)

    for n, (r, change) in enumerate(picks, 1):
        ds = pydicom.dcmread(r["dicom_path"])
        if change == "header set to CHEST":
            ds.BodyPartExamined = "CHEST"
        elif change == "header deleted" and "BodyPartExamined" in ds:
            del ds.BodyPartExamined
        elif change == "as is" and header_to_class(ds.get("BodyPartExamined"), classes) is None and not args.keep_empty:
            ds.BodyPartExamined = header_value(r, classes)
            change = "empty header filled with true body part (simulated)"
        name = f"{args.prefix}_{n:02d}.dcm"
        ds.save_as(out / name)
        hv = ds.get("BodyPartExamined")
        key.append(f"| {name} | {r['label']} | {change} | {hv if header_to_class(hv, classes) else '(empty)'} |")
    (out / "KEY.md").write_text("# Demo studies (presenter only)\n\nAll from the held-out test split. The dataset leaves BodyPartExamined "
                                "blank, so blank headers are filled with the true body part to simulate a hospital that records it. "
                                "Two studies are planted to fail: a wrong header and a deleted header.\n\n"
                                "| File | True body part | Change made | Header now says |\n| --- | --- | --- | --- |\n" + "\n".join(key) + "\n")
    print(f"{len(picks)} demo studies -> {out}/  (answer key: {out}/KEY.md)")
    print("\n".join(key))


if __name__ == "__main__":
    main()
