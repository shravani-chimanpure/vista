"""Defect normalization: detector class + confidence -> standard defect record.
YOLO itself is external; we only consume its output."""
import math
import re
from .schemas import DefectRecord

# Canonical classes of DsPCBSD+ (9 defect types).
CLASS_INFO = {
    "short": ("Short", "short circuit bridge between adjacent conductors copper bridging"),
    "spur": ("Spur", "spur copper protrusion extra copper projecting from conductor edge"),
    "spurious_copper": ("Spurious copper", "spurious copper residual unwanted copper island left after etching"),
    "open": ("Open", "open circuit broken trace discontinuity conductor break"),
    "mouse_bite": ("Mouse bite", "mouse bite notch missing copper edge of trace small bites reduced width"),
    "hole_breakage": ("Hole breakage", "hole breakage broken plated hole annular ring missing hole wall"),
    "conductor_scratch": ("Conductor scratch", "scratch scrape groove on conductor surface abrasion"),
    "conductor_foreign_object": ("Conductor foreign object", "foreign object contamination particle on conductor copper surface"),
    "base_material_foreign_object": ("Base material foreign object", "foreign material inclusion embedded in laminate base material substrate"),
}

_ALIASES = {
    "sh": "short", "short": "short", "short_circuit": "short",
    "sp": "spur", "spur": "spur",
    "sc": "spurious_copper", "spurious_copper": "spurious_copper",
    "op": "open", "open": "open", "open_circuit": "open",
    "mb": "mouse_bite", "mouse_bite": "mouse_bite", "mousebite": "mouse_bite",
    "hb": "hole_breakage", "hole_breakout": "hole_breakage", "hole_breakage": "hole_breakage",
    "cs": "conductor_scratch", "conductor_scratch": "conductor_scratch", "scratch": "conductor_scratch",
    "cfo": "conductor_foreign_object", "conductor_foreign_object": "conductor_foreign_object",
    "bmfo": "base_material_foreign_object", "base_material_foreign_object": "base_material_foreign_object",
}


def class_query(defect_class: str) -> str:
    label, kw = CLASS_INFO[defect_class]
    return f"{label} defect on printed circuit board. {kw}"


def _key(raw) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(raw).strip().lower()).strip("_")


def normalize(image_id: str, det: dict, idx: int) -> DefectRecord:
    did = f"{image_id}-D{idx:02d}"
    raw = det.get("class", det.get("label", ""))
    try:
        conf = float(det.get("confidence", det.get("conf")))
    except (TypeError, ValueError):
        return DefectRecord(did, image_id, str(raw), 0.0, det.get("bbox"), None, None,
                            "invalid", "missing or non-numeric confidence")
    if not 0.0 <= conf <= 1.0:
        return DefectRecord(did, image_id, str(raw), conf, det.get("bbox"), None, None,
                            "invalid", "confidence outside [0,1]")
    bbox = det.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return DefectRecord(did, image_id, str(raw), conf, bbox, None, None,
                            "invalid", "bbox must contain exactly four numeric values")
    try:
        bbox = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return DefectRecord(did, image_id, str(raw), conf, det.get("bbox"), None, None,
                            "invalid", "bbox contains a non-numeric value")
    if not all(math.isfinite(v) for v in bbox) or bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        return DefectRecord(did, image_id, str(raw), conf, bbox, None, None,
                            "invalid", "bbox must be finite and ordered as x1<=x2, y1<=y2")
    cls = _ALIASES.get(_key(raw))
    if cls is None:
        return DefectRecord(did, image_id, str(raw), conf, bbox, None, None,
                            "unknown_class", f"class '{raw}' not in defect taxonomy")
    return DefectRecord(did, image_id, str(raw), conf, bbox, cls,
                        CLASS_INFO[cls][0], "ok")


def normalize_file(payload: dict) -> list:
    image_id = payload.get("image_id", "unknown_image")
    return [normalize(image_id, d, i + 1) for i, d in enumerate(payload.get("detections", []))]
