"""Annotation eligibility rules for dataset export (Phase 04 spec §6).

Detection and recognition have separate eligibility functions. Reasons are
machine-readable codes paired with human-readable explanations so every
excluded sample can be reported.
"""
from __future__ import annotations

import json
import math

VALID_ORIENTATIONS = (0, 90, 180, 270)
# Minimum vertices for a usable text polygon (triangles and up).
MIN_VERTICES = 3
# Shoelace area below this (px^2) counts as degenerate (Phase 03 rule).
MIN_POLYGON_AREA = 4.0
MIN_BBOX_SIDE = 2


def _get(obj, name: str, default=None):
    """Field access that works for ORM objects and frozen snapshot dicts."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _polygon(poly: object) -> list:
    if isinstance(poly, str):
        return json.loads(poly)
    return list(poly)


def polygon_area(poly: list) -> float:
    """Signed shoelace area; absolute value used for magnitude checks."""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i][0], poly[i][1]
        x1, y1 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        s += x0 * y1 - x1 * y0
    return s / 2.0


def polygon_valid(poly: list, width: int | None = None,
                  height: int | None = None) -> tuple[bool, str]:
    """Geometry sanity checks shared by validation and eligibility."""
    if len(poly) < MIN_VERTICES:
        return False, "polygon_too_few_vertices"
    for pt in poly:
        if len(pt) != 2 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in pt
        ):
            return False, "polygon_non_finite_coordinate"
    area = abs(polygon_area(poly))
    if area <= 0:
        return False, "polygon_zero_area"
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    if (max(xs) - min(xs)) < MIN_BBOX_SIDE or (max(ys) - min(ys)) < MIN_BBOX_SIDE:
        return False, "polygon_degenerate_bbox"
    if area < MIN_POLYGON_AREA:
        return False, "polygon_degenerate_area"
    if width is not None and height is not None:
        if min(xs) < -1 or min(ys) < -1 or max(xs) > width + 1 or max(ys) > height + 1:
            return False, "polygon_out_of_bounds"
    return True, ""


def segments_intersect(p: list, q: list, r: list, s: list) -> bool:
    def orient(a, b, c) -> int:
        v = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
        return 0 if abs(v) < 1e-9 else (1 if v > 0 else 2)

    def on_seg(a, b, c) -> bool:
        return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

    o1, o2 = orient(p, q, r), orient(p, q, s)
    o3, o4 = orient(r, s, p), orient(r, s, q)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_seg(p, q, r):
        return True
    if o2 == 0 and on_seg(p, q, s):
        return True
    if o3 == 0 and on_seg(r, s, p):
        return True
    if o4 == 0 and on_seg(r, s, q):
        return True
    return False


def has_self_intersection(poly: list) -> bool:
    n = len(poly)
    edges = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # skip adjacent edges
            if segments_intersect(*edges[i], *edges[j]):
                return True
    return False


def detection_eligible(ann, width: int | None = None,
                       height: int | None = None) -> tuple[bool, str]:
    """Spec §6 detection eligibility. Human-confirmed transcription is NOT
    required for text detection; reviewed text without transcription uses the
    configured placeholder at export time."""
    if _get(ann, "status") == "rejected":
        return False, "annotation_rejected"
    if _get(ann, "ignore"):
        return False, "annotation_ignored"
    if _get(ann, "geometry_status") != "reviewed":
        return False, "geometry_not_human_reviewed"
    if _get(ann, "text_presence") != "text":
        return False, "text_presence_not_confirmed_text"
    poly = _polygon(_get(ann, "polygon"))
    ok, code = polygon_valid(poly, width, height)
    if not ok:
        return False, code
    return True, ""


def recognition_eligible(ann, dictionary_chars: set[str] | None = None
                         ) -> tuple[bool, str]:
    """Spec §6 recognition eligibility. Crop success is checked at export
    time (crop generation can fail on real pixels); dictionary compatibility
    is checked here when a dictionary is supplied."""
    if _get(ann, "status") == "rejected":
        return False, "annotation_rejected"
    if _get(ann, "ignore"):
        return False, "annotation_ignored"
    if _get(ann, "geometry_status") != "reviewed":
        return False, "geometry_not_human_reviewed"
    if _get(ann, "text_presence") != "text":
        return False, "text_presence_not_confirmed_text"
    if _get(ann, "transcription_status") != "reviewed":
        return False, "transcription_not_human_reviewed"
    text = (_get(ann, "transcription") or "").strip()
    if not text:
        return False, "transcription_empty"
    if _get(ann, "orientation", 0) not in VALID_ORIENTATIONS:
        return False, "reading_orientation_invalid"
    if dictionary_chars is not None:
        unsupported = sorted(set(text) - dictionary_chars)
        if unsupported:
            return False, "unsupported_characters:" + ",".join(unsupported)
    return True, ""


def reason_text(code: str) -> str:
    """Human-readable explanation for a machine-readable reason code."""
    base = code.split(":", 1)[0]
    detail = code.split(":", 1)[1] if ":" in code else ""
    table = {
        "annotation_rejected": "Annotation was rejected by a human reviewer",
        "annotation_ignored": "Annotation is flagged ignore",
        "geometry_not_human_reviewed": "Polygon geometry has not been human-reviewed",
        "text_presence_not_confirmed_text": "Text presence not confirmed as text",
        "polygon_too_few_vertices": "Polygon has fewer than 3 vertices",
        "polygon_non_finite_coordinate": "Polygon contains non-finite coordinates",
        "polygon_zero_area": "Polygon has zero area",
        "polygon_degenerate_bbox": "Polygon bounding box side shorter than 2 px",
        "polygon_degenerate_area": "Polygon area below 4 px^2 (degenerate artifact)",
        "polygon_out_of_bounds": "Polygon extends outside the image bounds",
        "polygon_self_intersection": "Polygon self-intersects",
        "transcription_not_human_reviewed": "Transcription has not been human-reviewed",
        "transcription_empty": "Transcription is empty",
        "reading_orientation_invalid": "Reading orientation not in 0/90/180/270",
        "unsupported_characters": "Transcription contains characters outside the "
                                   "recognition dictionary",
        "crop_failed": "Rectified crop could not be generated",
        "image_not_geometry_complete": "Source drawing lacks explicit geometry-complete "
                                        "confirmation (detection export requires it)",
        "image_failed_validation": "Source image failed validation",
        "split_unassigned": "Image has no manual split assignment",
    }
    msg = table.get(base, base)
    if detail:
        msg += f" [{detail}]"
    return msg