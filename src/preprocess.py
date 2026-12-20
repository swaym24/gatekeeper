"""Raw DICOM datasets -> 256x256 PNGs + manifest.csv.

  python -m src.preprocess inspect --raw data/raw/unifesp            # look before you process
  python -m src.preprocess unifesp --raw data/raw/unifesp --out data/processed/xray
  python -m src.preprocess series  --raw data/raw/ct_brain --label Brain --modality CT --out data/processed/ct

Manifest columns: image, patient, group_source, modality, label, source, series, + DICOM header fields.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pydicom
from PIL import Image
from tqdm import tqdm

from .dicom_io import HEADER_FIELDS, letterbox, load_dicom_image, pick_series_slices, slice_position
from .labels import UNIFESP_ID_TO_NAME, unifesp_ids, unifesp_target

IMG_SIZE = 256
_BAD_IDS = {"", "anonymous", "anon", "none", "unknown", "0", "nan", "null"}


def _md5(s: str, n: int = 16) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:n]


def norm_uid(s) -> str:
    """Competition files are named <SOPInstanceUID>-c.dcm; strip the suffix so names match the CSV."""
    return re.sub(r"-c$", "", str(s).strip())


def iter_dicoms(raw: Path):
    for p in raw.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".dcm":
            yield p


def group_id(hdr: dict, fallback: str) -> tuple[str, str]:
    """Who this image belongs to, for the patient-level split. Falls back to study, then file."""
    pid = (hdr.get("PatientID") or "").strip()
    if pid.lower() not in _BAD_IDS:
        return pid, "PatientID"
    study = (hdr.get("StudyInstanceUID") or "").strip()
    if study:
        return "study_" + study, "StudyInstanceUID"
    return "file_" + _md5(fallback, 12), "file"


def write_png(img, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(letterbox(img, IMG_SIZE)).save(out_path)


def save_manifest(rows: list[dict], out_dir: Path) -> Path:
    mf = out_dir / "manifest.csv"
    df = pd.DataFrame(rows)
    if mf.exists():  # re-running adds to the manifest (e.g. several CT sources into one folder)
        df = pd.concat([pd.read_csv(mf, dtype={"series": str, "patient": str}), df], ignore_index=True)
        df = df.drop_duplicates(subset=["image"], keep="last")
    df.to_csv(mf, index=False)
    print(f"manifest: {len(df)} rows -> {mf}")
    return mf


def find_label_csv(raw: Path) -> Path:
    cands = []
    for c in raw.rglob("*.csv"):
        try:
            cols = set(pd.read_csv(c, nrows=0).columns)
        except Exception:
            continue
        if {"SOPInstanceUID", "Target"} <= cols:
            cands.append(c)
    if not cands:
        sys.exit(f"No CSV with SOPInstanceUID and Target columns under {raw}.\n"
                 f"Run: python -m src.preprocess inspect --raw {raw}  and send me the output.")
    cands.sort(key=lambda p: ("train" not in p.name.lower(), len(str(p))))
    return cands[0]


# --------------------------------------------------------------------------- inspect
def do_inspect(raw: Path) -> None:
    files = list(iter_dicoms(raw))
    print(f"\nFolder: {raw.resolve()}\nDICOM files: {len(files)}")
    tops = Counter(p.relative_to(raw).parts[0] if len(p.relative_to(raw).parts) > 1 else "." for p in files)
    print("By top-level folder:", dict(tops.most_common(10)))
    for c in sorted(raw.rglob("*.csv")):
        try:
            d = pd.read_csv(c)
        except Exception as e:  # noqa: BLE001
            print(f"\nCSV {c.name}: unreadable ({e})")
            continue
        print(f"\nCSV {c.relative_to(raw)}: {len(d)} rows, columns {list(d.columns)}")
        print(d.head(3).to_string(index=False))
        if {"SOPInstanceUID", "Target"} <= set(d.columns):
            n_lab = d["Target"].map(lambda t: len(unifesp_ids(t)))
            print(f"\n  single-label rows: {(n_lab == 1).sum()}, multi-label rows (will be dropped): {(n_lab > 1).sum()}")
            fine = d.loc[n_lab == 1, "Target"].map(lambda t: UNIFESP_ID_TO_NAME.get(unifesp_ids(t)[0], "?"))
            coarse = d["Target"].map(unifesp_target).dropna()
            print("  fine labels:", dict(Counter(fine).most_common()))
            print("  our classes:", dict(Counter(coarse).most_common()))
            matched = d["SOPInstanceUID"].map(norm_uid).isin({norm_uid(p.stem) for p in files}).mean()
            print(f"  CSV rows whose file name matches a .dcm: {matched:.0%}")
    print("\nSample files:")
    for p in random.Random(0).sample(files, min(3, len(files))):
        try:
            img, hdr = load_dicom_image(str(p))
            keep = {k: hdr[k] for k in ("Modality", "BodyPartExamined", "PatientID", "Rows", "Columns",
                                        "PhotometricInterpretation", "PixelSpacing")}
            print(f"  OK  {p.name}: image {img.shape}  {keep}")
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {p.name}: {type(e).__name__}: {e}")


# --------------------------------------------------------------------------- UNIFESP X-ray
def do_unifesp(raw: Path, out: Path) -> None:
    csv_path = find_label_csv(raw)
    df = pd.read_csv(csv_path)
    files = list(iter_dicoms(raw))
    idx = {norm_uid(p.stem): p for p in files}
    keys = df["SOPInstanceUID"].map(norm_uid)
    print(f"labels: {csv_path.name} ({len(df)} rows); DICOM files found: {len(files)}")
    if (~keys.isin(idx)).mean() > 0.2:  # names don't carry the UID: index by header instead
        print("File names don't match the CSV, so indexing by DICOM header (one-off).")
        idx = {}
        for p in tqdm(files, desc="headers"):
            try:
                uid = pydicom.dcmread(str(p), stop_before_pixels=True, specific_tags=["SOPInstanceUID"]).SOPInstanceUID
                idx[norm_uid(uid)] = p
            except Exception:
                continue

    rows, dropped = [], Counter()
    for uid, target in tqdm(list(zip(keys, df["Target"])), desc="UNIFESP"):
        label = unifesp_target(target)
        if label is None:
            dropped["multi-label or invalid target"] += 1
            continue
        p = idx.get(uid)
        if p is None:
            dropped["file not found"] += 1
            continue
        try:
            img, hdr = load_dicom_image(str(p))
        except Exception as e:  # noqa: BLE001
            dropped[f"read error ({type(e).__name__}: {str(e)[:80]})"] += 1
            continue
        out_png = out / "images" / f"{_md5(uid)}.png"
        write_png(img, out_png)
        pid, src = group_id(hdr, uid)
        row = {"image": str(out_png), "patient": pid, "group_source": src, "modality": "XR", "label": label,
               "source": "unifesp", "series": hdr.get("SeriesInstanceUID") or uid, "sop_uid": uid, "dicom_path": str(p),
               "fine_label": UNIFESP_ID_TO_NAME[unifesp_ids(target)[0]], "raw_target": str(target)}
        row.update({k: hdr.get(k) for k in HEADER_FIELDS if k not in row})
        rows.append(row)

    print("dropped:", dict(dropped) or "none")
    if any(k.startswith("read error") for k in dropped):
        print("  Read errors usually mean a compressed DICOM codec is missing: pip install -r requirements.txt")
    if not rows:
        sys.exit("No images processed. Run the inspect command and send me its output.")
    print("grouped by:", dict(Counter(r["group_source"] for r in rows)))
    print("classes:", dict(Counter(r["label"] for r in rows).most_common()))
    save_manifest(rows, out)


# --------------------------------------------------------------------------- CT / MRI series
def do_series(raw: Path, out: Path, label: str, modality: str, source: str, k: int,
              max_series: int, seed: int) -> None:
    """Group every DICOM under `raw` by SeriesInstanceUID (works for nested or flat folders),
    keep up to `max_series` series, and save k slices spread through each volume."""
    files = list(iter_dicoms(raw))
    print(f"{len(files)} DICOM files under {raw}; reading headers to group them into series")
    series: dict[str, list] = defaultdict(list)
    for p in tqdm(files, desc="headers"):
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            continue
        if "LOCALIZER" in str(ds.get("ImageType", "")).upper():
            continue  # scout / localiser image, not part of the volume
        sid = str(ds.get("SeriesInstanceUID", "") or p.parent)
        series[sid].append((slice_position(ds), str(p)))

    sids = sorted(series)
    random.Random(seed).shuffle(sids)
    sids = [s for s in sids if len(series[s]) >= 3][:max_series]
    rows, errors = [], Counter()
    for sid in tqdm(sids, desc=f"{source}:{label}"):
        items = sorted(series[sid])
        for i in pick_series_slices(len(items), k):
            path = items[i][1]
            try:
                img, hdr = load_dicom_image(path)
            except Exception as e:  # noqa: BLE001
                errors[f"{type(e).__name__}: {str(e)[:100]}"] += 1
                continue
            out_png = out / "images" / f"{source}_{_md5(sid, 12)}_{i:04d}.png"
            write_png(img, out_png)
            pid, src = group_id(hdr, sid)
            row = {"image": str(out_png), "patient": pid, "group_source": src, "modality": modality,
                   "label": label, "source": source, "series": sid, "slice_idx": i, "n_slices": len(items),
                   "dicom_path": path}
            row.update({kk: hdr.get(kk) for kk in HEADER_FIELDS if kk not in row})
            rows.append(row)
    if errors:
        print("slices that failed to load:", dict(errors.most_common(3)))
    if not rows:
        sys.exit("No series processed. Send me the output above.")
    print(f"series kept: {len(sids)}, slices saved: {len(rows)}")
    save_manifest(rows, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("--raw", required=True)
    b = sub.add_parser("unifesp")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("series")
    c.add_argument("--raw", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--modality", required=True, choices=["CT", "MR"])
    c.add_argument("--source", default=None)
    c.add_argument("--k", type=int, default=5, help="slices kept per series")
    c.add_argument("--max-series", type=int, default=300)
    c.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.cmd == "inspect":
        do_inspect(Path(args.raw))
    elif args.cmd == "unifesp":
        do_unifesp(Path(args.raw), Path(args.out))
    else:
        do_series(Path(args.raw), Path(args.out), args.label, args.modality,
                  args.source or Path(args.raw).name, args.k, args.max_series, args.seed)
