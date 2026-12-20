"""Unit tests. Run from the project folder: pytest -q"""
import glob

import numpy as np
import pandas as pd
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset

from src.dicom_io import letterbox, load_dicom_image
from src.labels import XRAY_CLASSES, REGION_CLASSES, header_to_class, unifesp_target
from src.split import assert_no_leakage, build_groups, dedup, patient_split


# ---------------------------------------------------------------- helpers
def write_dicom(path, arr, **tags):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientID = "t"
    ds.Modality = tags.pop("Modality", "CR")
    ds.PhotometricInterpretation = tags.pop("PhotometricInterpretation", "MONOCHROME2")
    ds.SamplesPerPixel = tags.pop("SamplesPerPixel", 1)
    if arr.ndim == 3 and ds.SamplesPerPixel == 1:
        ds.NumberOfFrames = arr.shape[0]
        ds.Rows, ds.Columns = arr.shape[1:]
    else:
        ds.Rows, ds.Columns = arr.shape[:2]
    bits = 8 if arr.dtype == np.uint8 else 16
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits, bits - 1, 0
    if ds.SamplesPerPixel == 3:
        ds.PlanarConfiguration = 0
    for k, v in tags.items():
        setattr(ds, k, v)
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path))


# ---------------------------------------------------------------- labels
def test_unifesp_mapping():
    assert unifesp_target("3") == "Chest"
    assert unifesp_target("13") == "Spine"       # lumbar spine
    assert unifesp_target("17") == "Skull"       # sinus
    assert unifesp_target("21") == "Hand"        # wrist
    assert unifesp_target("1") == "Foot"         # ankle
    assert unifesp_target("19") == "Other"       # thigh
    assert unifesp_target("9 21") is None        # two labels: dropped
    assert unifesp_target("99") is None
    assert unifesp_target(float("nan")) is None


def test_header_to_class():
    assert header_to_class("CHEST", XRAY_CLASSES) == "Chest"
    assert header_to_class("CHEST", REGION_CLASSES) == "Thorax"
    assert header_to_class("L-SPINE", XRAY_CLASSES) == "Spine"
    assert header_to_class("ABDOMEN", XRAY_CLASSES) == "Other"
    assert header_to_class("HEAD", REGION_CLASSES) == "Brain"
    assert header_to_class("", XRAY_CLASSES) is None
    assert header_to_class(float("nan"), XRAY_CLASSES) is None


# ---------------------------------------------------------------- DICOM loading
def test_monochrome1_is_inverted(tmp_path):
    arr = np.zeros((32, 32), dtype=np.uint16)
    arr[:16] = 4000  # top half stored bright
    write_dicom(tmp_path / "m1.dcm", arr, PhotometricInterpretation="MONOCHROME1")
    write_dicom(tmp_path / "m2.dcm", arr, PhotometricInterpretation="MONOCHROME2")
    img1, _ = load_dicom_image(str(tmp_path / "m1.dcm"))
    img2, _ = load_dicom_image(str(tmp_path / "m2.dcm"))
    assert img2[0, 0, 0] > img2[-1, 0, 0]
    assert img1[0, 0, 0] < img1[-1, 0, 0]


def test_ct_uses_hounsfield_windows(tmp_path):
    arr = np.full((16, 16), 1024, dtype=np.uint16)  # stored 1024 -> 0 HU with intercept -1024
    write_dicom(tmp_path / "ct.dcm", arr, Modality="CT", RescaleSlope=1, RescaleIntercept=-1024)
    img, hdr = load_dicom_image(str(tmp_path / "ct.dcm"))
    assert img.shape == (16, 16, 3) and hdr["Modality"] == "CT"
    assert img[0, 0, 0] < img[0, 0, 1]  # water (0 HU) is darker in the brain window than in soft tissue


def test_multiframe_and_rgb(tmp_path):
    write_dicom(tmp_path / "mf.dcm", np.random.randint(0, 4000, (5, 20, 30), dtype=np.uint16))
    img, _ = load_dicom_image(str(tmp_path / "mf.dcm"))
    assert img.shape == (20, 30, 3)
    write_dicom(tmp_path / "rgb.dcm", np.random.randint(0, 255, (20, 30, 3), dtype=np.uint8),
                SamplesPerPixel=3, PhotometricInterpretation="RGB")
    img, _ = load_dicom_image(str(tmp_path / "rgb.dcm"))
    assert img.shape == (20, 30, 3)


def test_letterbox_keeps_shape():
    tall = np.full((200, 100, 3), 255, np.uint8)
    out = letterbox(tall, 64)
    assert out.shape == (64, 64, 3)
    assert out[32, 2].max() == 0 and out[32, 32].min() > 200  # black side bars, image in the middle


# ---------------------------------------------------------------- split and duplicates
def test_split_has_no_leakage():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"image": [f"i{i}" for i in range(n)], "patient": [f"p{rng.integers(0, 150)}" for _ in range(n)],
                       "label": rng.choice(["Chest", "Knee", "Hand", "Foot"], size=n, p=[.5, .2, .2, .1]),
                       "series": [f"s{i}" for i in range(n)]})
    out = patient_split(df, seed=1)
    assert_no_leakage(out)
    assert set(out["split"]) == {"train", "val", "test"}
    assert 0.6 < (out["split"] == "train").mean() < 0.8


def test_groups_link_patient_and_study():
    df = pd.DataFrame({"patient": ["a", "b", "c"], "StudyInstanceUID": ["s1", "s1", "s2"]})
    g = build_groups(df)
    assert g[0] == g[1] != g[2]  # different PatientIDs but same study -> same person


def test_dedup_removes_copies_across_patients(tmp_path):
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64)) * 255).astype(np.uint8)
    other = (rng.random((64, 64)) * 255).astype(np.uint8)
    for name, arr in [("a", base), ("b", base), ("c", other)]:
        Image.fromarray(arr).save(tmp_path / f"{name}.png")
    df = pd.DataFrame({"image": [str(tmp_path / f"{n}.png") for n in "abc"], "series": ["1", "2", "3"],
                       "patient": ["p1", "p2", "p3"]})
    kept, info = dedup(df)
    assert info["removed"] == 1 and info["removed_cross_patient"] == 1 and len(kept) == 2


@pytest.mark.parametrize("mf", glob.glob("data/processed/*/manifest_split.csv"))
def test_real_manifest_has_no_leakage(mf):
    assert_no_leakage(pd.read_csv(mf, dtype={"series": str, "patient": str, "group": str, "StudyInstanceUID": str}))
