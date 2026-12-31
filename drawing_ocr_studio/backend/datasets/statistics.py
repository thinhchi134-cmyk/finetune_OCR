"""Dataset statistics (Phase 04 spec §13).

Pixel-size bins are diagnostic categories, not universal OCR performance
thresholds, and no model accuracy is inferred from dataset statistics.
"""
from __future__ import annotations

import json
from collections import Counter

DEFAULT_PIXEL_BINS = [16, 24, 32, 48, 64, 96, 128, 192, 256]
# Representative training resize policies used for projected-size reporting
# (diagnostic only; the real resize belongs to the training transform).
REC_INPUT_HEIGHT = 48
DET_LONG_SIDE = 1920


def _bin_of(value: int, bins: list[int]) -> str:
    for b in bins:
        if value < b:
            return f"<{b}"
    return f">={bins[-1]}"


def build_statistics(snapshot: dict, split_plan: dict, det_stats: dict,
                     rec_stats: dict, excluded: dict, pixel_bins: list[int],
                     source_projects: list[dict]) -> dict:
    images = snapshot["images"]
    annotations = [a for anns in snapshot["annotations_by_image"].values()
                   for a in anns]
    assignments = split_plan["assignments"]

    poly_w: list[int] = []
    poly_h: list[int] = []
    poly_area_bins: Counter = Counter()
    orientations: Counter = Counter()
    small_text = 0
    for ann in annotations:
        raw = ann.get("polygon")
        if isinstance(raw, str):
            pts = json.loads(raw)
        elif isinstance(raw, list) and raw:
            pts = raw
        else:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        w = int(max(xs) - min(xs))
        h = int(max(ys) - min(ys))
        poly_w.append(w)
        poly_h.append(h)
        poly_area_bins[_bin_of(min(w, h), pixel_bins)] += 1
        orientations[str(ann.get("orientation", 0))] += 1
        if min(w, h) < 24:
            small_text += 1

    crop_dims: list[tuple[int, int]] = rec_stats.get("crop_dims") or []
    trans_lengths = [len(a.get("transcription") or "")
                     for a in annotations if a.get("transcription")]
    char_freq: Counter = Counter()
    for a in annotations:
        char_freq.update(a.get("transcription") or "")

    img_dims = Counter()
    for img in images:
        img_dims[f"{img['width']}x{img['height']}"] += 1

    categories: Counter = Counter()
    for img in images:
        categories[img.get("category") or "(none)"] += 1

    # Projected text sizes under representative resize policies (diagnostic).
    det_projected = []
    for w, h in zip(poly_w, poly_h):
        long_side = max(w, h) or 1
        scale = DET_LONG_SIDE / long_side
        det_projected.append(round(min(w, h) * scale, 1))

    return {
        "source_projects": len(source_projects),
        "source_images": len(images),
        "eligible_detection_images": det_stats.get("eligible_images", 0),
        "positive_text_polygons": det_stats.get("positive_polygons", 0),
        "ignored_polygons": det_stats.get("ignored_polygons", 0),
        "placeholder_polygons": det_stats.get("placeholder_polygons", 0),
        "recognition_crops": rec_stats.get("crops", 0),
        "excluded_annotations": excluded.get("annotations", 0),
        "excluded_images": excluded.get("images", 0),
        "split_distribution": split_plan["group_counts"],
        "achieved_ratios": split_plan["achieved_ratios"],
        "image_dimension_distribution": dict(img_dims),
        "text_polygon_width_bins": dict(Counter(_bin_of(w, pixel_bins) for w in poly_w)),
        "text_polygon_height_bins": dict(Counter(_bin_of(h, pixel_bins) for h in poly_h)),
        "text_polygon_min_side_bins": dict(poly_area_bins),
        "text_orientation_distribution": dict(orientations),
        "recognition_crop_dimension_bins": dict(
            Counter(_bin_of(min(w, h), pixel_bins) for w, h in crop_dims)),
        "transcription_length_distribution": {
            "count": len(trans_lengths),
            "min": min(trans_lengths) if trans_lengths else 0,
            "max": max(trans_lengths) if trans_lengths else 0,
            "mean": round(sum(trans_lengths) / len(trans_lengths), 2)
            if trans_lengths else 0,
        },
        "character_frequency_top50": dict(char_freq.most_common(50)),
        "distinct_characters": len(char_freq),
        "drawing_category_distribution": dict(categories),
        "rejected_count": sum(1 for a in annotations if a.get("status") == "rejected"),
        "unreadable_count": sum(1 for a in annotations
                                if a.get("transcription_status") == "unreadable"),
        "small_text_instances": small_text,
        "small_text_definition": "min(polygon width, height) < 24 px (diagnostic bin)",
        "projected_text_height_under_rec_resize48": 48,
        "projected_text_min_side_under_det_1920_sample": det_projected[:20],
        "note": "Bins and projections are diagnostic categories; they are not "
                "OCR accuracy predictions.",
    }