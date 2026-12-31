"""Pure-Python polygon geometry + official DET matching reproduction (Phase 06A).

The primary detection metrics of Phase 06 are computed by the OFFICIAL
PaddleOCR evaluator (``ppocr/metrics/eval_det_iou.py``, class
``DetectionIoUEvaluator``: shapely intersections, strict ``IoU > 0.5``,
index-order greedy one-to-one matching, don't-care rules, micro-average
aggregation) inside the evaluation worker, which runs in the approved global
interpreter where shapely is available.

This module serves two purposes:

* pure-Python polygon geometry (area, bbox, ear-clipping triangulation,
  convex-clipping intersection) usable from the backend venv, which has no
  shapely dependency;
* :func:`official_reproduce`, a diagnostic adapter that replicates the
  official evaluator's matching decisions so per-pair match details can be
  persisted for error analysis (the official evaluator only exposes
  aggregates).  Parity of the adapter's counts against the official
  evaluator's per-image counts is verified in the worker environment by
  ``scripts/phase06_evaluator_parity.py``; adapter results are reported
  separately as diagnostics and are NEVER mixed into official metrics.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

# Official defaults (ppocr/metrics/eval_det_iou.py:14).  Not configurable
# from yml in PaddleOCR v3.8.0; kept as constants so reports can cite them.
OFFICIAL_IOU_CONSTRAINT = 0.5
OFFICIAL_AREA_PRECISION_CONSTRAINT = 0.5

Point = Sequence[float]
Polygon = Sequence[Point]


# --------------------------------------------------------------------------
# basic geometry
# --------------------------------------------------------------------------

def poly_area(points: Polygon) -> float:
    """Absolute shoelace area of a simple polygon (0 for degenerate)."""
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return abs(acc) / 2.0


def signed_area(points: Polygon) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return acc / 2.0


def bbox(points: Polygon) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_overlap(a: Polygon, b: Polygon, eps: float = 0.0) -> bool:
    ax0, ay0, ax1, ay1 = bbox(a)
    bx0, by0, bx1, by1 = bbox(b)
    return not (ax1 <= bx0 + eps or bx1 <= ax0 + eps or ay1 <= by0 + eps or by1 <= ay0 + eps)


def _ccw(points: Polygon) -> list:
    return list(points) if signed_area(points) >= 0 else list(points)[::-1]


def _seg_intersect(p1, p2, p3, p4) -> bool:
    """True if open segments p1p2 and p3p4 properly cross (no endpoint touch)."""
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def is_simple(points: Polygon) -> bool:
    """Approximation of shapely ``is_valid`` for simple polygons.

    Mirrors the official evaluator's guard (invalid polygons are skipped on
    both GT and prediction sides): requires >=3 finite points, positive area
    and no proper crossing between non-adjacent edges.
    """
    n = len(points)
    if n < 3:
        return False
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
    if poly_area(points) <= 1e-9:
        return False
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            c, d = points[j], points[(j + 1) % n]
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # adjacent edges share a vertex
            if _seg_intersect(a, b, c, d):
                return False
    return True


def triangulate(points: Polygon) -> list[list]:
    """Ear-clipping triangulation of a simple polygon (CCW-normalised).

    Returns a list of triangles as ``[[x, y], [x, y], [x, y]]``.  Degenerate
    input yields ``[]``.  Used to decompose arbitrary simple polygons into
    convex parts so intersection areas can be computed exactly with
    convex-clipping.
    """
    poly = _ccw(points)
    n = len(poly)
    if n < 3 or poly_area(poly) <= 1e-9:
        return []
    idx = list(range(n))
    tris: list[list] = []
    guard = 0
    while len(idx) > 3 and guard < 10 * n * n + 100:
        guard += 1
        ear_found = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if signed_area([a, b, c]) <= 1e-12:
                continue  # reflex or degenerate
            contains = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = poly[j]
                if _in_triangle(p, a, b, c):
                    contains = True
                    break
            if contains:
                continue
            tris.append([list(a), list(b), list(c)])
            idx.pop(k)
            ear_found = True
            break
        if not ear_found:
            break
    if len(idx) == 3 and guard <= 10 * n * n + 100:
        tris.append([list(poly[i]) for i in idx])
    return tris


def _in_triangle(p, a, b, c) -> bool:
    def sgn(o1, o2, o3):
        v = (o2[0] - o1[0]) * (o3[1] - o1[1]) - (o2[1] - o1[1]) * (o3[0] - o1[0])
        if v > 1e-12:
            return 1
        if v < -1e-12:
            return -1
        return 0
    d1 = sgn(a, b, p)
    d2 = sgn(b, c, p)
    d3 = sgn(c, a, p)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _clip_subject_by_clipper(subject: list, clipper: list) -> list:
    """Sutherland-Hodgman: clip ``subject`` (any simple polygon) by the
    convex polygon ``clipper`` (CCW).  Exact for convex subject polygons;
    used only on triangle pairs, hence always convex."""
    out = list(subject)
    m = len(clipper)
    for i in range(m):
        if not out:
            return []
        a, b = clipper[i], clipper[(i + 1) % m]
        res = []
        for j in range(len(out)):
            cur = out[j]
            prev = out[j - 1]
            cur_side = _side(a, b, cur)
            prev_side = _side(a, b, prev)
            cur_in = cur_side >= -1e-12
            prev_in = prev_side >= -1e-12
            if cur_in and not prev_in:
                res.append(_line_intersect(a, b, prev, cur))
            if cur_in:
                res.append(cur)
            elif prev_in:
                res.append(_line_intersect(a, b, prev, cur))
        out = res
    return out


def _side(a, b, p) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _line_intersect(a, b, c, d):
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    den = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx)
    if abs(den) < 1e-15:
        return list(c)
    t = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / den
    return [ax + t * (bx - ax), ay + t * (by - ay)]


def intersection_area(a: Polygon, b: Polygon) -> float:
    """Exact intersection area of two simple polygons.

    Bounding-box prefilter, then ear-clipping triangulation of both and
    convex-clipping intersection per triangle pair (Sutherland-Hodgman).
    Handles concave and disconnected intersections.
    """
    if not _bbox_overlap(a, b):
        return 0.0
    ta = triangulate(a)
    tb = triangulate(b)
    if not ta or not tb:
        return 0.0
    total = 0.0
    for tri_a in ta:
        ab = bbox(tri_a)
        for tri_b in tb:
            if not _bbox_overlap(tri_a, tri_b):
                continue
            clipped = _clip_subject_by_clipper(tri_a, _ccw(tri_b))
            if len(clipped) >= 3:
                total += poly_area(clipped)
    return total


def iou(a: Polygon, b: Polygon) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = poly_area(a) + poly_area(b) - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


def inter_over_gt(gt: Polygon, pred: Polygon) -> float:
    area = poly_area(gt)
    if area <= 1e-9:
        return 0.0
    return intersection_area(gt, pred) / area


def inter_over_pred(gt: Polygon, pred: Polygon) -> float:
    area = poly_area(pred)
    if area <= 1e-9:
        return 0.0
    return intersection_area(gt, pred) / area


def centroid(points: Polygon) -> tuple[float, float]:
    n = len(points)
    if n == 0:
        return (0.0, 0.0)
    # vertex mean (stable for convex-ish text boxes; documented choice)
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def centroid_distance(a: Polygon, b: Polygon) -> float:
    ax, ay = centroid(a)
    bx, by = centroid(b)
    return math.hypot(ax - bx, ay - by)


def oriented_height(points: Polygon) -> float:
    """Documented oriented text-height estimator.

    For every polygon edge, project all vertices on the edge normal and take
    the extent; the minimum extent over edges approximates the thickness of
    the text region across its stroke direction (i.e. the "height" of a
    rotated text line).  Used for the text-size strata; it is a diagnostic
    estimate, not a readability claim.
    """
    n = len(points)
    if n < 3:
        return 0.0
    best = float("inf")
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        ex, ey = x2 - x1, y2 - y1
        length = math.hypot(ex, ey)
        if length <= 1e-9:
            continue
        nx, ny = -ey / length, ex / length
        proj = [p[0] * nx + p[1] * ny for p in points]
        best = min(best, max(proj) - min(proj))
    return 0.0 if best == float("inf") else best


def principal_angle_deg(points: Polygon) -> float:
    """Orientation of the minimum-area rotated rectangle, in [0, 90).

    Approximated by the edge angle of the longest edge of the convex hull
    bounding box frame; diagnostic only.
    """
    n = len(points)
    if n < 2:
        return 0.0
    best_len = 0.0
    best_angle = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        length = math.hypot(x2 - x1, y2 - y1)
        if length > best_len:
            best_len = length
            best_angle = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
    return best_angle % 90.0


def angle_difference(a: float, b: float) -> float:
    d = abs(a - b) % 90.0
    return min(d, 90.0 - d)


# --------------------------------------------------------------------------
# official matching reproduction (diagnostic adapter)
# --------------------------------------------------------------------------

def _per_image_metrics(gt_care: int, det_care: int, matched: int) -> dict:
    """Zero-denominator semantics of ppocr/metrics/eval_det_iou.py:175-186."""
    if gt_care == 0:
        recall = 1.0
        precision = 0.0 if det_care > 0 else 1.0
    else:
        recall = matched / gt_care
        precision = (matched / det_care) if det_care > 0 else 0.0
    if precision + recall <= 0.0:
        hmean = 0.0
    else:
        hmean = 2.0 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "hmean": hmean,
        "tp": matched,
        "fp": det_care - matched,
        "fn": gt_care - matched,
    }


def official_reproduce(
    gt_items: Iterable[dict],
    pred_items: Iterable[dict],
    iou_constraint: float = OFFICIAL_IOU_CONSTRAINT,
    area_precision_constraint: float = OFFICIAL_AREA_PRECISION_CONSTRAINT,
) -> dict:
    """Replicate ``DetectionIoUEvaluator.evaluate_image`` decision-for-decision.

    ``gt_items`` / ``pred_items``: sequences of ``{"points": [...], "ignore": bool?}``.
    Returns the match pairs plus counts and per-image metrics using the
    official rules: invalid polygons skipped on both sides, GT ``ignore``
    never matches, predictions overlapping a don't-care GT with
    ``inter/pred_area > area_precision_constraint`` become don't-care,
    index-order greedy one-to-one matching with strict ``IoU > iou_constraint``.
    """
    gts = list(gt_items)
    preds = list(pred_items)

    valid_gt_idx: list[int] = []
    gt_ignore: set[int] = set()
    invalid_gt_idx: list[int] = []
    for i, item in enumerate(gts):
        if not is_simple(item.get("points") or []):
            invalid_gt_idx.append(i)
            continue
        valid_gt_idx.append(i)
        if item.get("ignore"):
            gt_ignore.add(i)

    valid_pred_idx: list[int] = []
    invalid_pred_idx: list[int] = []
    dontcare_pred: set[int] = set()
    for i, item in enumerate(preds):
        if not is_simple(item.get("points") or []):
            invalid_pred_idx.append(i)
            continue
        valid_pred_idx.append(i)

    gt_polys = {i: gts[i]["points"] for i in valid_gt_idx}
    pred_polys = {i: preds[i]["points"] for i in valid_pred_idx}

    for pi in valid_pred_idx:
        for gi in gt_ignore:
            parea = poly_area(pred_polys[pi])
            if parea <= 1e-9:
                continue
            if intersection_area(gt_polys[gi], pred_polys[pi]) / parea > area_precision_constraint:
                dontcare_pred.add(pi)
                break

    gt_care = len([i for i in valid_gt_idx if i not in gt_ignore])
    det_care = len([i for i in valid_pred_idx if i not in dontcare_pred])

    pairs: list[tuple[int, int]] = []
    gt_used: set[int] = set()
    det_used: set[int] = set()
    for gi in valid_gt_idx:
        if gi in gt_ignore:
            continue
        for pi in valid_pred_idx:
            if pi in dontcare_pred:
                continue
            if gi in gt_used or pi in det_used:
                continue
            if iou(gt_polys[gi], pred_polys[pi]) > iou_constraint:
                gt_used.add(gi)
                det_used.add(pi)
                pairs.append((gi, pi))

    metrics = _per_image_metrics(gt_care, det_care, len(pairs))
    return {
        "pairs": pairs,
        "gt_care": gt_care,
        "det_care": det_care,
        "det_matched": len(pairs),
        "gt_ignore_indices": sorted(gt_ignore),
        "dontcare_pred_indices": sorted(dontcare_pred),
        "invalid_gt_indices": invalid_gt_idx,
        "invalid_pred_indices": invalid_pred_idx,
        "metrics": metrics,
    }


def aggregate_official(per_image: Iterable[dict]) -> dict:
    """Micro-average aggregation identical to ``combine_results``
    (ppocr/metrics/eval_det_iou.py:199-225): sum counts, then metrics.

    NOTE: the official aggregation uses DIFFERENT zero-denominator semantics
    than the per-image rule — when the TOTAL ground-truth count is zero the
    official aggregate recall is ``0`` (not ``1`` as in ``evaluate_image``),
    and likewise precision is ``0`` when the total prediction count is zero.
    """
    gt_care = sum(m["gt_care"] for m in per_image)
    det_care = sum(m["det_care"] for m in per_image)
    matched = sum(m["det_matched"] for m in per_image)
    recall = 0.0 if gt_care == 0 else matched / gt_care
    precision = 0.0 if det_care == 0 else matched / det_care
    if precision + recall == 0:
        hmean = 0.0
    else:
        hmean = 2.0 * precision * recall / (precision + recall)
    metrics = {"precision": precision, "recall": recall, "hmean": hmean}
    metrics.update({"gt_care": gt_care, "det_care": det_care, "det_matched": matched})
    return metrics


# --------------------------------------------------------------------------
# diagnostic error classification (separate from official counts)
# --------------------------------------------------------------------------

DEFAULT_DIAG_THRESHOLDS: dict[str, float] = {
    "localization_iou": 0.8,          # matched but below this IoU => localization error
    "localization_center_frac": 0.5,  # centroid distance > frac * gt height => localization
    "partial_pred_coverage": 0.6,     # inter/pred_area >= this and not a clean match
    "partial_gt_coverage": 0.9,       # inter/gt_area below this => gt not fully covered
    "split_coverage": 0.8,            # combined inter/gt_area >= this over >=2 preds
    "merge_pred_coverage": 0.6,       # inter/pred_area >= this over >=2 distinct gts
    "duplicate_coverage": 0.6,        # inter/pred_area vs matched gt >= this
    "evidence_center_frac": 2.0,      # ambiguous-evidence radius (x gt height)
}


def classify_diagnostics(
    gt_items: Sequence[dict],
    pred_items: Sequence[dict],
    repro: dict,
    thresholds: dict[str, float] | None = None,
) -> list[dict]:
    """Geometry diagnostics layered ON TOP of the official TP/FP/FN assignment.

    Official counts are never altered.  Categories may overlap; items with
    ambiguous evidence are reported as ``uncertain`` rather than forced into
    a single category.  Returns one record per relevant GT/prediction item:
    ``{"side", "index", "categories", "evidence"}``.
    """
    th = dict(DEFAULT_DIAG_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    records: list[dict] = []
    gt_polys = [g["points"] for g in gt_items]
    pred_polys = [p["points"] for p in pred_items]
    pairs = repro.get("pairs", [])
    matched_gt = {gi for gi, _ in pairs}
    matched_pred = {pi for _, pi in pairs}
    pair_of = {pi: gi for gi, pi in pairs}

    # pair-level geometry evidence for matched pairs
    for gi, pi in pairs:
        g, p = gt_polys[gi], pred_polys[pi]
        inter = intersection_area(g, p)
        gh = oriented_height(g) or 1.0
        ev = {
            "iou": iou(g, p),
            "intersection_area": inter,
            "inter_over_gt": inter / max(poly_area(g), 1e-9),
            "inter_over_pred": inter / max(poly_area(p), 1e-9),
            "centroid_distance": centroid_distance(g, p),
            "centroid_distance_over_gt_height": centroid_distance(g, p) / gh,
            "gt_oriented_height": oriented_height(g),
            "pred_oriented_height": oriented_height(p),
            "orientation_difference_deg": angle_difference(
                principal_angle_deg(g), principal_angle_deg(p)
            ),
        }
        cats = []
        if ev["iou"] < th["localization_iou"] or \
           ev["centroid_distance_over_gt_height"] > th["localization_center_frac"]:
            cats.append("localization_error")
        if cats:
            records.append({"side": "pred", "index": pi, "gt_index": gi,
                            "categories": cats, "evidence": ev})

    # per-prediction diagnostics
    for pi, p in enumerate(pred_items):
        if pi in repro.get("invalid_pred_indices", []):
            records.append({"side": "pred", "index": pi, "categories": ["invalid_prediction"],
                            "evidence": {}})
            continue
        if pi in repro.get("dontcare_pred_indices", []):
            records.append({"side": "pred", "index": pi, "categories": ["ignored_region"],
                            "evidence": {}})
            continue
        cats = []
        ev: dict[str, Any] = {}
        pp = pred_polys[pi]
        parea = poly_area(pp) or 1e-9
        # merge: one prediction overlapping multiple distinct ground truths
        # (applies to matched predictions too — that is the merge error)
        overlapping_gts = [gi for gi, g in enumerate(gt_polys)
                           if gi not in repro.get("invalid_gt_indices", [])
                           and inter_over_pred(g, pp) >= th["merge_pred_coverage"]]
        if len(overlapping_gts) >= 2:
            cats.append("merged_detection")
            ev["merged_gt_indices"] = overlapping_gts
        if pi in matched_pred:
            if cats:
                records.append({"side": "pred", "index": pi,
                                "categories": sorted(set(cats)), "evidence": ev})
            continue  # pair-level localization evidence handled above
        # duplicate: unmatched pred substantially overlapping a matched gt
        for gi in matched_gt:
            cov = inter_over_pred(gt_polys[gi], pp)
            if cov >= th["duplicate_coverage"]:
                cats.append("duplicate_detection")
                ev["duplicate_gt_index"] = gi
                ev["inter_over_pred_vs_matched_gt"] = cov
        # partial: overlaps some gt, covers only part / fails match criterion
        best_gt, best_cov_gt, best_cov_pred = None, 0.0, 0.0
        for gi, g in enumerate(gt_polys):
            if gi in repro.get("invalid_gt_indices", []):
                continue
            cov_pred = inter_over_pred(g, pp)
            if cov_pred <= 0.0:
                continue
            cov_gt = inter_over_gt(g, pp)
            if cov_pred > best_cov_pred:
                best_gt, best_cov_gt, best_cov_pred = gi, cov_gt, cov_pred
        if best_gt is not None:
            ev["partial_gt_index"] = best_gt
            ev["inter_over_pred"] = best_cov_pred
            ev["inter_over_gt"] = best_cov_gt
            if best_cov_pred >= th["partial_pred_coverage"] and best_cov_gt < th["partial_gt_coverage"]:
                cats.append("partial_detection")
        if not cats and ev:
            cats.append("uncertain")
        elif not cats and best_gt is not None:
            # evidence exists (some overlap) but below every threshold
            gh = oriented_height(gt_polys[best_gt]) or 1.0
            if centroid_distance(gt_polys[best_gt], pp) <= th["evidence_center_frac"] * gh:
                cats.append("uncertain")
        if cats:
            records.append({"side": "pred", "index": pi, "categories": sorted(set(cats)),
                            "evidence": ev})

    # per-GT diagnostics: split detection + missed (FN) context
    for gi, g in enumerate(gt_items):
        if gi in repro.get("invalid_gt_indices", []):
            continue
        if gi in repro.get("gt_ignore_indices", []):
            records.append({"side": "gt", "index": gi, "categories": ["ignored_region"],
                            "evidence": {}})
            continue
        if gi in matched_gt:
            continue
        garea = poly_area(gt_polys[gi]) or 1e-9
        covering = []
        for pi, pp in enumerate(pred_polys):
            if pi in repro.get("invalid_pred_indices", []) or pi in matched_pred:
                continue
            cov = inter_over_gt(gt_polys[gi], pp)
            if cov > 0.0:
                covering.append((pi, cov))
        ev = {"gt_oriented_height": oriented_height(gt_polys[gi])}
        cats = []
        total = sum(c for _, c in covering)
        if len(covering) >= 2 and total >= th["split_coverage"]:
            cats.append("split_detection")
            ev["split_pred_indices"] = [pi for pi, _ in covering]
            ev["combined_inter_over_gt"] = total
        elif covering:
            cats.append("partial_detection")
            ev["partial_pred_indices"] = [pi for pi, _ in covering]
            ev["combined_inter_over_gt"] = total
        if not cats:
            # missed by every prediction: pure FN, no geometric ambiguity
            pass
        if cats:
            records.append({"side": "gt", "index": gi, "categories": sorted(set(cats)),
                            "evidence": ev})
    return records