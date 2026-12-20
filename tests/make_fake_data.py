"""Builds small fake datasets shaped like the real ones, to smoke-test the whole pipeline.

  python tests/make_fake_data.py      -> data/raw/fake_unifesp, data/raw/fake_ct_brain, data/raw/fake_ct_spine

Not used for any result: the images are synthetic patterns, not anatomy.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset

ROOT = Path("data/raw")
rng = np.random.default_rng(0)


def save(path: Path, arr: np.ndarray, **tags):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = arr.shape
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 16, 12, 11, 0, 1
    for k, v in tags.items():
        if v is not None:
            setattr(ds, k, v)
    ds.PixelData = arr.astype(np.uint16).tobytes()
    ds.save_as(str(path))


def fake_unifesp(n=320):
    out = ROOT / "fake_unifesp"
    ids = [3, 13, 18, 15, 16, 9, 11, 6, 0, 5]  # chest, lumbar, skull, pelvis, shoulder, hand, knee, feet, abdomen, elbow
    rows = []
    for i in range(n):
        tid = ids[i % len(ids)]
        k = ids.index(tid)
        h, w = (200, 160) if k % 2 else (160, 200)  # non-square, like real X-rays
        arr = rng.random((h, w)) * 600
        arr[(k * 15) % h:(k * 15) % h + 15, :] += 3000  # class-specific pattern
        study, series, sop = f"1.2.840.1.{i // 3}", f"1.2.840.2.{i}", f"1.2.840.3.{i}"
        header = {3: "CHEST", 13: "LSPINE", 18: "SKULL", 15: "PELVIS", 16: "SHOULDER", 9: "HAND", 11: "KNEE",
                  6: "FOOT", 0: "ABDOMEN", 5: "ELBOW"}[tid]
        if i % 9 == 0:
            header = "CHEST"  # wrong header on purpose
        if i % 4 == 0:
            header = None  # missing header
        save(out / "train" / study / series / f"{sop}-c.dcm", arr, Modality="CR", PatientID=f"P{i // 3}",
             StudyInstanceUID=study, SeriesInstanceUID=series, SOPInstanceUID=sop, BodyPartExamined=header,
             PhotometricInterpretation="MONOCHROME1" if i % 5 == 0 else "MONOCHROME2",
             ImagerPixelSpacing=[0.15, 0.15], Manufacturer=random.choice(["A", "B"]))
        rows.append({"SOPInstanceUID": sop, "Target": f"{tid} 21" if i % 40 == 0 else str(tid)})
    pd.DataFrame(rows).to_csv(out / "train.csv", index=False)


def fake_ct(label, n_series=24, offset=0):
    out = ROOT / f"fake_ct_{label.lower()}"
    files = []
    for s in range(n_series):
        n_slices = int(rng.integers(12, 25))
        for z in range(n_slices):
            hu = rng.normal(40, 20, (64, 64))
            if label == "Brain":
                hu[16:48, 16:48] += 60
            else:
                hu[28:36, :] += 900  # bone band
            files.append((hu, s, z))
    random.Random(0).shuffle(files)  # flat folder, slices of all series mixed together
    for n, (hu, s, z) in enumerate(files):
        save(out / f"img_{n:05d}.dcm", (hu + 1024).clip(0, 4095), Modality="CT", RescaleSlope=1, RescaleIntercept=-1024,
             PatientID=f"{label}{s // 2}", StudyInstanceUID=f"1.2.9.{offset}.{s}", SeriesInstanceUID=f"1.2.8.{offset}.{s}",
             SOPInstanceUID=f"1.2.7.{offset}.{n}", ImagePositionPatient=[0, 0, float(z * 2.5)], PixelSpacing=[0.7, 0.7],
             SliceThickness=2.5, BodyPartExamined={"Brain": "HEAD", "Spine": "CSPINE"}[label],
             SeriesDescription={"Brain": "AX BRAIN", "Spine": "C-SPINE BONE"}[label])


if __name__ == "__main__":
    fake_unifesp()
    fake_ct("Brain", offset=1)
    fake_ct("Spine", offset=2)
    print("fake data in data/raw/fake_*")
