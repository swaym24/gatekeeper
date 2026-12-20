"""DICOM loading with the intensity handling the brief asks for:
modality LUT, VOI LUT / windowing, MONOCHROME1 inversion, fixed CT windows, MRI normalisation,
plus multi-frame and colour files, and aspect-preserving resizing.
"""
from __future__ import annotations

import numpy as np
import pydicom
from PIL import Image

try:  # pydicom >= 3
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
except ImportError:  # pydicom 2.x
    from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut

# Fixed CT windows (name, centre HU, width HU), stacked as the 3 image channels.
CT_WINDOWS = (("brain", 40, 80), ("soft_tissue", 40, 400), ("bone", 400, 1800))

HEADER_FIELDS = [
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID",
    "Modality", "BodyPartExamined", "SeriesDescription", "StudyDescription", "ProtocolName",
    "Rows", "Columns", "PixelSpacing", "SliceThickness", "PhotometricInterpretation",
    "ViewPosition", "PatientSex", "PatientAge", "Manufacturer", "InstanceNumber",
]
_NUMERIC_FIELDS = {"Rows", "Columns", "PixelSpacing", "SliceThickness", "InstanceNumber"}


def _first_float(v) -> float | None:
    try:
        if not isinstance(v, (str, bytes)) and hasattr(v, "__getitem__"):
            v = v[0]
        return float(v)
    except Exception:
        return None


def read_header(ds: pydicom.Dataset) -> dict:
    out = {}
    for f in HEADER_FIELDS:
        v = ds.get(f, None)
        if f == "PixelSpacing" and v is None:
            v = ds.get("ImagerPixelSpacing", None)  # CR/DX X-rays usually store it here
        if v is None or (isinstance(v, str) and not v.strip()):
            out[f] = None
        elif f in _NUMERIC_FIELDS:
            out[f] = _first_float(v)
        else:
            out[f] = str(v).strip() or None
    return out


def stretch(arr: np.ndarray, lo_p: float = 0.5, hi_p: float = 99.5) -> np.ndarray:
    """Robust min-max to uint8 using percentiles (ignores burned-in text and hot pixels)."""
    arr = np.asarray(arr, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, np.uint8)
    lo, hi = np.percentile(finite, [lo_p, hi_p])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def window(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    lo, hi = center - width / 2, center + width / 2
    return (np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def to_display(ds: pydicom.Dataset) -> np.ndarray:
    """Pixel data -> HxWx3 uint8 image, following the modality's display rules."""
    px = ds.pixel_array
    n_frames = int(ds.get("NumberOfFrames", 1) or 1)
    if n_frames > 1:  # multi-frame: middle frame
        px = px[px.shape[0] // 2]
    modality = str(ds.get("Modality", "")).upper()

    if int(ds.get("SamplesPerPixel", 1) or 1) > 1:  # colour (secondary capture, screenshots)
        g = stretch(px[..., :3].astype(np.float32).mean(-1))
        return np.stack([g] * 3, -1)

    if modality == "CT":
        hu = apply_modality_lut(px, ds).astype(np.float32)  # RescaleSlope/Intercept -> Hounsfield units
        return np.stack([window(hu, c, w) for _, c, w in CT_WINDOWS], -1)

    if modality == "MR":
        g = stretch(px, 1.0, 99.0)  # MR has no absolute scale: per-image percentiles
    else:  # CR / DX / other projection X-ray
        arr = px
        try:
            arr = apply_modality_lut(arr, ds)
        except Exception:
            pass
        try:
            arr = apply_voi_lut(arr, ds, index=0)  # WindowCenter/Width or VOI LUT sequence
        except Exception:
            pass
        g = stretch(arr)

    if str(ds.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        g = 255 - g  # MONOCHROME1 stores bone as dark; invert so bone is bright like MONOCHROME2
    return np.stack([g] * 3, -1)


def load_dicom_image(path: str) -> tuple[np.ndarray, dict]:
    """Return (HxWx3 uint8 image at full resolution, header dict)."""
    ds = pydicom.dcmread(path, force=True)
    if "PhotometricInterpretation" not in ds and int(ds.get("SamplesPerPixel", 1) or 1) == 1:
        ds.PhotometricInterpretation = "MONOCHROME2"  # required tag missing in some exports: use the default
    return to_display(ds), read_header(ds)


def letterbox(img: np.ndarray, size: int = 256) -> np.ndarray:
    """Pad to a square with black, then resize. Keeps the anatomy's shape (a hand stays tall)."""
    h, w = img.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, img.shape[2]), np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    canvas[y:y + h, x:x + w] = img
    return np.asarray(Image.fromarray(canvas).resize((size, size), Image.LANCZOS))


def slice_position(ds: pydicom.Dataset) -> float:
    """Position along the patient axis, for ordering slices of a CT/MR series."""
    ipp = ds.get("ImagePositionPatient", None)
    try:
        if ipp is not None and len(ipp) == 3:
            return float(ipp[2])
    except Exception:
        pass
    for k in ("SliceLocation", "InstanceNumber"):
        v = _first_float(ds.get(k, None))
        if v is not None:
            return v
    return 0.0


def pick_series_slices(n_slices: int, k: int = 5) -> list[int]:
    """Indices of k representative slices at 10/30/50/70/90 % depth."""
    if n_slices <= k:
        return list(range(n_slices))
    fr = np.linspace(0.1, 0.9, k)
    return sorted({int(round(f * (n_slices - 1))) for f in fr})
