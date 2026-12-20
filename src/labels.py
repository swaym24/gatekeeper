"""Label maps: raw dataset labels -> the classes the Shealth brief asks for.

X-ray target classes (brief): Chest, Spine, Skull, Pelvis, Shoulder, Hand, Knee, Foot (+ Other)
CT/MRI target regions (brief): Brain, Thorax, Abdomen, Pelvis, Spine, Limb (limb joints)
"""
from __future__ import annotations

import re

XRAY_CLASSES = ["Chest", "Spine", "Skull", "Pelvis", "Shoulder", "Hand", "Knee", "Foot", "Other"]
REGION_CLASSES = ["Brain", "Thorax", "Abdomen", "Pelvis", "Spine", "Limb"]

# UNIFESP X-ray Body Part Classifier: the 'Target' column holds space-separated class ids.
# Confirmed against the competition's data page (Abdomen = 0 ... Wrist = 21).
UNIFESP_ID_TO_NAME = {
    0: "Abdomen", 1: "Ankle", 2: "Cervical Spine", 3: "Chest", 4: "Clavicles", 5: "Elbow",
    6: "Feet", 7: "Finger", 8: "Forearm", 9: "Hand", 10: "Hip", 11: "Knee", 12: "Lower Leg",
    13: "Lumbar Spine", 14: "Others", 15: "Pelvis", 16: "Shoulder", 17: "Sinus", 18: "Skull",
    19: "Thigh", 20: "Thoracic Spine", 21: "Wrist",
}

# Fine UNIFESP name -> brief class. Anything not listed becomes "Other".
UNIFESP_NAME_TO_TARGET = {
    "Chest": "Chest",
    "Cervical Spine": "Spine", "Lumbar Spine": "Spine", "Thoracic Spine": "Spine",
    "Skull": "Skull", "Sinus": "Skull",
    "Pelvis": "Pelvis", "Hip": "Pelvis",
    "Shoulder": "Shoulder", "Clavicles": "Shoulder",
    "Hand": "Hand", "Wrist": "Hand", "Finger": "Hand",
    "Knee": "Knee",
    "Feet": "Foot", "Ankle": "Foot",
}


def unifesp_ids(target_field) -> list[int]:
    return [int(t) for t in str(target_field).split() if t.strip().isdigit()]


def unifesp_target(target_field) -> str | None:
    """Map a UNIFESP 'Target' cell (e.g. '3' or '9 21') to one of XRAY_CLASSES.

    Images with two or more labels are dropped (None): the brief wants one body part per
    image, and mixed images add label noise. Unknown ids are dropped too.
    """
    ids = unifesp_ids(target_field)
    if len(ids) != 1 or ids[0] not in UNIFESP_ID_TO_NAME:
        return None
    return UNIFESP_NAME_TO_TARGET.get(UNIFESP_ID_TO_NAME[ids[0]], "Other")


# Worklist a PACS would route to (used by the API's suggested_queue field).
QUEUE_FOR = {
    "Chest": "Chest", "Thorax": "Chest",
    "Skull": "Neuro", "Brain": "Neuro",
    "Spine": "Neuro/MSK",
    "Pelvis": "Body", "Abdomen": "Body",
    "Shoulder": "MSK", "Hand": "MSK", "Knee": "MSK", "Foot": "MSK", "Limb": "MSK",
    "Other": "General",
}

# Free-text BodyPartExamined -> our classes. First keyword found wins; each keyword lists the
# class to use for X-ray first, then for CT/MRI, so the same table serves every modality.
_HEADER_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("ABDOMEN", ("Abdomen", "Other")),
    ("CSPINE", ("Spine",)), ("TSPINE", ("Spine",)), ("LSPINE", ("Spine",)), ("SPINE", ("Spine",)),
    ("CHEST", ("Chest", "Thorax")), ("THORAX", ("Chest", "Thorax")), ("LUNG", ("Chest", "Thorax")),
    ("BRAIN", ("Brain", "Skull")), ("SKULL", ("Skull", "Brain")), ("HEAD", ("Skull", "Brain")),
    ("SINUS", ("Skull", "Brain")),
    ("PELVIS", ("Pelvis",)), ("HIP", ("Pelvis", "Limb")),
    ("SHOULDER", ("Shoulder", "Limb")), ("CLAVICLE", ("Shoulder", "Limb")),
    ("HAND", ("Hand", "Limb")), ("WRIST", ("Hand", "Limb")), ("FINGER", ("Hand", "Limb")),
    ("KNEE", ("Knee", "Limb")),
    ("FOOT", ("Foot", "Limb")), ("FEET", ("Foot", "Limb")), ("ANKLE", ("Foot", "Limb")),
    ("ELBOW", ("Limb",)), ("FOREARM", ("Limb",)), ("THIGH", ("Limb",)), ("LEG", ("Limb",)), ("ARM", ("Limb",)),
]


def header_to_class(value, classes: list[str]) -> str | None:
    """Normalise a free-text BodyPartExamined value to one of `classes`.

    Returns None when the header is empty (missing metadata), "Other" (if that class exists)
    when the text names a part outside `classes`, else "Unrecognised".
    """
    if value is None or isinstance(value, float):  # pandas NaN is a float
        return None
    key = re.sub(r"[^A-Z]", "", str(value).upper())
    if key in {"", "NAN", "NONE", "UNKNOWN", "NULL"}:
        return None
    for kw, candidates in _HEADER_KEYWORDS:
        if kw in key:
            for c in candidates:
                if c in classes:
                    return c
            break
    return "Other" if "Other" in classes else "Unrecognised"
