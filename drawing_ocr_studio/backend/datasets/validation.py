"""Dataset validation before export (Phase 04 spec §7).

Distinguishes blocking errors, warnings and informational messages. Every
excluded sample carries a machine-readable reason plus a human-readable
explanation. The human transcription is preserved verbatim: nothing is
silently normalized, stripped, replaced or corrected.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .eligibility import (
    _get,
    has_self_intersection,
    polygon_valid,
    reason_text,
)

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg"}
# Transcription characters that break the tab/newline label format.
_LABEL_BREAKERS = ("\t", "\n", "\r")
CONTROL_CHARS = set(range(0x20)) | {0x7F}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_geometry(annotation, width: int, height: int) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    raw = _get(annotation, "polygon")
    poly = json.loads(raw) if isinstance(raw, str) else list(raw)
    ok, code = polygon_valid(poly, width, height)
    if not ok:
        errors.append({"reason": code, "explanation": reason_text(code),
                       "annotation_id": _get(annotation, "ann_code")})
    elif has_self_intersection(poly):
        errors.append({"reason": "polygon_self_intersection",
                       "explanation": reason_text("polygon_self_intersection"),
                       "annotation_id": _get(annotation, "ann_code")})
    return errors, warnings


def validate_review(annotation, image) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    code = _get(annotation, "ann_code")
    if _get(annotation, "ignore") and _get(annotation, "status") == "rejected":
        warnings.append({"reason": "ignore_reject_inconsistent",
                         "explanation": "Annotation is both ignored and rejected",
                         "annotation_id": code})
    if _get(annotation, "status") == "rejected" and _get(annotation, "text_presence") == "text":
        warnings.append({"reason": "rejected_with_text_presence",
                         "explanation": "Rejected annotation still marked as text",
                         "annotation_id": code})
    if (_get(annotation, "geometry_status") == "proposed"
            and _get(annotation, "transcription_status") == "reviewed"):
        warnings.append({"reason": "reviewed_text_on_unreviewed_geometry",
                         "explanation": "Transcription reviewed while geometry still proposed",
                         "annotation_id": code})
    if _get(annotation, "text_presence") == "ambiguous":
        warnings.append({"reason": "ambiguous_text_presence",
                         "explanation": "Text presence left ambiguous",
                         "annotation_id": code})
    return errors, warnings


def validate_transcription(annotation, dictionary_chars: set[str] | None
                           ) -> tuple[list[dict], list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    info: list[dict] = []
    code = _get(annotation, "ann_code")
    text = _get(annotation, "transcription") or ""
    if not text:
        if _get(annotation, "transcription_status") == "reviewed":
            warnings.append({"reason": "reviewed_empty_transcription",
                             "explanation": "Transcription reviewed but empty",
                             "annotation_id": code})
        return errors, warnings, info
    for ch in _LABEL_BREAKERS:
        if ch in text:
            warnings.append({
                "reason": "transcription_breaks_label_format",
                "explanation": "Transcription contains a tab/newline character that "
                               "breaks the PaddleOCR label line format; the sample is "
                               "excluded from REC export, original text preserved",
                "annotation_id": code,
                "char": repr(ch),
            })
    ctrl = sorted({hex(ord(c)) for c in text if ord(c) in CONTROL_CHARS
                   and c not in _LABEL_BREAKERS})
    if ctrl:
        warnings.append({"reason": "transcription_control_characters",
                         "explanation": "Unexpected control characters in transcription",
                         "annotation_id": code, "chars": ctrl})
    if text != text.strip():
        info.append({"reason": "transcription_leading_trailing_whitespace",
                     "explanation": "Transcription has leading/trailing whitespace; "
                                    "preserved verbatim",
                     "annotation_id": code})
    if len(text) > 1000:
        warnings.append({"reason": "recognition_label_too_long",
                         "explanation": f"Recognition label length {len(text)} > 1000",
                         "annotation_id": code})
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        errors.append({"reason": "transcription_not_utf8",
                       "explanation": reason_text("transcription_not_utf8"),
                       "annotation_id": code})
    if dictionary_chars is not None:
        unsup = sorted(set(text) - dictionary_chars)
        if unsup:
            warnings.append({
                "reason": "unsupported_characters:" + ",".join(unsup),
                "explanation": reason_text("unsupported_characters:" + ",".join(unsup)),
                "annotation_id": code,
                "characters": unsup,
            })
    return errors, warnings, info


def validate_dataset(images, annotations_by_image: dict, project_id: str,
                     dictionary_chars: set[str] | None = None) -> dict:
    """Full pre-export validation over a frozen snapshot.

    images / annotations_by_image are plain dicts (snapshot records), not ORM
    objects, so validation works on the frozen snapshot as well as live DB.
    """
    blocking: list[dict] = []
    warnings: list[dict] = []
    info: list[dict] = []
    excluded_images: list[dict] = []
    excluded_annotations: list[dict] = []

    seen_ids: set[str] = set()
    hashes: dict[str, list[str]] = {}
    for img in images:
        iid = img["id"]
        if iid in seen_ids:
            blocking.append({"reason": "duplicate_image_id",
                             "explanation": "Image id appears more than once",
                             "image_id": iid})
        seen_ids.add(iid)
        hashes.setdefault(img["sha256"], []).append(iid)

    for sha, ids in hashes.items():
        if len(ids) > 1:
            warnings.append({"reason": "duplicate_image_hash",
                             "explanation": "Identical source-image hashes across "
                                            "images; leakage check will enforce a "
                                            "single partition",
                             "image_ids": ids, "sha256": sha})

    per_image: dict[str, dict] = {}
    for img in images:
        errs, warns = _validate_image_record(img)
        for e in errs:
            blocking.append({**e, "image_id": img["id"]})
        warnings.extend(warns)
        anns = annotations_by_image.get(img["id"], [])
        geom_errs: list[dict] = []
        for ann in anns:
            e, w = validate_geometry(ann, img["width"], img["height"])
            geom_errs.extend(e)
            warnings.extend(w)
            e2, w2, i2 = validate_transcription(ann, dictionary_chars)
            blocking.extend(e2)
            warnings.extend(w2)
            info.extend(i2)
            e3, w3 = validate_review(ann, img)
            blocking.extend(e3)
            warnings.extend(w3)
            if ann["status"] == "proposed" or ann["geometry_status"] == "proposed":
                pass  # unresolved proposals are reported at image level below
        seen_codes: set[str] = set()
        for ann in anns:
            if ann["ann_code"] in seen_codes:
                blocking.append({"reason": "duplicate_annotation_id",
                                 "explanation": "Repeated annotation id in one image",
                                 "annotation_id": ann["ann_code"], "image_id": img["id"]})
            seen_codes.add(ann["ann_code"])
        overlaps = _overlapping_pairs(anns)
        if overlaps:
            warnings.append({"reason": "overlapping_annotations",
                             "explanation": "Suspicious overlapping annotations reported "
                                            "but not merged or deleted",
                             "image_id": img["id"], "pairs": overlaps})
        blocked = bool(errs or geom_errs)
        per_image[img["id"]] = {
            "image_id": img["id"],
            "errors": errs + geom_errs,
            "geometry_complete": bool(img.get("geometry_complete")),
            "transcription_complete": bool(img.get("transcription_complete")),
            "annotations": anns,
            "blocked": blocked,
        }
        if blocked:
            excluded_images.append({
                "image_id": img["id"], "filename": img["filename"],
                "reason": "image_failed_validation",
                "explanation": reason_text("image_failed_validation"),
            })
        elif not img.get("geometry_complete"):
            excluded_images.append({
                "image_id": img["id"], "filename": img["filename"],
                "reason": "image_not_geometry_complete",
                "explanation": reason_text("image_not_geometry_complete"),
            })
        unresolved = [a["ann_code"] for a in anns
                      if a["geometry_status"] == "proposed"
                      and a["text_presence"] in ("text", "ambiguous")]
        if unresolved and not blocked:
            warnings.append({"reason": "unresolved_proposed_annotations",
                             "explanation": "Image carries unresolved proposed "
                                            "annotations; excluded from DET export "
                                            "until geometry-complete is confirmed",
                             "image_id": img["id"], "annotation_ids": unresolved[:20],
                             "count": len(unresolved)})

    for img_id, rec in per_image.items():
        if rec["blocked"]:
            continue
        for ann in rec["annotations"]:
            if ann["status"] == "rejected":
                excluded_annotations.append({
                    "annotation_id": ann["ann_code"], "image_id": img_id,
                    "reason": "annotation_rejected",
                    "explanation": reason_text("annotation_rejected"),
                })
            elif ann["ignore"]:
                excluded_annotations.append({
                    "annotation_id": ann["ann_code"], "image_id": img_id,
                    "reason": "annotation_ignored",
                    "explanation": reason_text("annotation_ignored"),
                })

    status = ("validation_failed" if blocking
              else "validation_passed_with_warnings" if warnings
              else "validation_passed")
    return {
        "status": status,
        "blocking_errors": blocking,
        "warnings": warnings,
        "information": info,
        "excluded_images": excluded_images,
        "excluded_annotations": excluded_annotations,
        "images": per_image,
    }


def _validate_image_record(img: dict) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    path = Path(img["stored_path"])
    if not path.exists():
        errors.append({"reason": "source_image_missing",
                       "explanation": reason_text("source_image_missing"),
                       "filename": img["filename"]})
        return errors, warnings
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        warnings.append({"reason": "unsupported_image_format",
                         "explanation": f"Format {path.suffix} not in png/jpg/jpeg",
                         "filename": img["filename"]})
    data = np.fromfile(str(path), dtype=np.uint8)
    decoded = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        errors.append({"reason": "image_not_decodable",
                       "explanation": "Image cannot be decoded",
                       "filename": img["filename"]})
        return errors, warnings
    h, w = decoded.shape[:2]
    if w != img["width"] or h != img["height"]:
        errors.append({"reason": "image_dimensions_mismatch",
                       "explanation": f"Stored {img['width']}x{img['height']} vs "
                                      f"decoded {w}x{h}",
                       "filename": img["filename"]})
    actual = _sha256_file(path)
    if actual != img["sha256"]:
        errors.append({"reason": "image_sha256_mismatch",
                       "explanation": "Stored SHA256 does not match file",
                       "filename": img["filename"]})
    return errors, warnings


def _overlapping_pairs(anns: list[dict], iou_thr: float = 0.5,
                       max_candidates: int = 50000) -> list[list[str]]:
    """Report suspicious overlaps (IoU > thr); never merge or delete.

    Bounding-box pre-filter: disjoint bboxes imply IoU == 0 exactly, so the
    filter is lossless and keeps the pair scan tractable for large images
    (hundreds of annotations → ~n²/2 cheap bbox tests, few expensive IoU
    calls).
    """
    pairs: list[list[str]] = []
    polys: list[tuple[str, list, float, float, float, float]] = []
    for a in anns:
        if a["status"] == "rejected":
            continue
        raw = a["polygon"]
        p = raw if isinstance(raw, list) else json.loads(raw)
        arr = np.asarray(p, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 3:
            continue
        polys.append((a["ann_code"], p,
                      float(arr[:, 0].min()), float(arr[:, 1].min()),
                      float(arr[:, 0].max()), float(arr[:, 1].max())))
    checked = 0
    for i in range(len(polys)):
        _, _, ax0, ay0, ax1, ay1 = polys[i]
        for j in range(i + 1, len(polys)):
            _, _, bx0, by0, bx1, by1 = polys[j]
            if bx0 >= ax1 or bx1 <= ax0 or by0 >= ay1 or by1 <= ay0:
                continue  # disjoint bboxes → IoU == 0
            if checked >= max_candidates:
                return pairs
            checked += 1
            ia = _polygon_iou(polys[i][1], polys[j][1])
            if ia > iou_thr:
                pairs.append([polys[i][0], polys[j][0], round(ia, 3)])
    return pairs[:50]


def _polygon_iou(a: list, b: list) -> float:
    """IoU of two polygons on a bbox-local mask (scaled down if > 2048 px)."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    if pa.ndim != 2 or pb.ndim != 2 or pa.shape[0] < 3 or pb.shape[0] < 3:
        return 0.0
    minx = min(pa[:, 0].min(), pb[:, 0].min())
    miny = min(pa[:, 1].min(), pb[:, 1].min())
    maxx = max(pa[:, 0].max(), pb[:, 0].max())
    maxy = max(pa[:, 1].max(), pb[:, 1].max())
    w = int(np.ceil(maxx - minx)) + 1
    h = int(np.ceil(maxy - miny)) + 1
    scale = min(1.0, 2046.0 / max(w, h))
    pa = (pa - [minx, miny]) * scale
    pb = (pb - [minx, miny]) * scale
    w = max(1, int(np.ceil(w * scale)))
    h = max(1, int(np.ceil(h * scale)))
    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_a, [pa.astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [pb.astype(np.int32)], 1)
    inter = int(cv2.bitwise_and(mask_a, mask_b).sum())
    union = int(cv2.bitwise_or(mask_a, mask_b).sum())
    return float(inter) / float(union) if union else 0.0