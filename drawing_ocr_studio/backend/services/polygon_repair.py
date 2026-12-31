"""Polygon auto-repair for export-blocking geometry errors (Phase 06G+).

Only the two machine-repairable polygon errors are touched:
``polygon_self_intersection`` (bowtie quads from Auto-OCR vertex ordering)
and ``polygon_out_of_bounds`` (vertices past the image edge).

Repair strategies never invent vertices outside the original vertex extent
clamped to the image bounds:

* ``hull_refit``  — vertices reordered into their convex-hull cycle (keeps
  every original vertex; fixes bowtie self-intersections and out-of-bounds
  overhang once clamped);
* ``bbox_refit``  — axis-aligned bounding box of the clamped vertices
  (last resort when the hull degenerates, e.g. collinear vertices).

Rejected/ignored annotations are repaired like any other: export validation
runs ``validate_geometry`` over ALL annotations, so one bad polygon blocks
its whole image. Statuses, review flags and transcriptions are never
touched; the repair is recorded in the annotation provenance.
"""
from __future__ import annotations

from ..datasets.eligibility import (
    MIN_BBOX_SIDE,
    has_self_intersection,
    polygon_valid,
)
from ..datasets.validation import validate_geometry

REPAIRABLE_REASONS = frozenset({"polygon_self_intersection", "polygon_out_of_bounds"})


def bad_polygon_reasons(annotation, width: int, height: int) -> list[str]:
    """Machine-readable geometry reasons for one annotation (ORM or snapshot dict)."""
    errs, _ = validate_geometry(annotation, width, height)
    return [e["reason"] for e in errs]


def _convex_hull(points: list[list[float]]) -> list[list[float]]:
    """Andrew's monotone chain; drops duplicate and collinear points."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) < 3:
        return [[x, y] for x, y in pts]

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [[x, y] for x, y in lower[:-1] + upper[:-1]]


def _clamp(poly: list, width: int, height: int) -> list[list[float]]:
    return [[min(max(float(p[0]), 0.0), float(width)),
             min(max(float(p[1]), 0.0), float(height))] for p in poly]


def _same(a: list, b: list, eps: float = 1e-6) -> bool:
    return len(a) == len(b) and all(
        abs(p[0] - q[0]) < eps and abs(p[1] - q[1]) < eps for p, q in zip(a, b))


def repair_polygon(poly: list, width: int, height: int) -> tuple[list | None, str | None]:
    """Return ``(new_polygon, strategy)`` or ``(None, None)`` when unrepairable.

    The result always passes ``polygon_valid`` and has no self-intersection.
    Every vertex is derived from the original (clamped) vertex set, so the
    repaired region never extends beyond the original extent.
    """
    orig = [[float(p[0]), float(p[1])] for p in poly]
    clamped = _clamp(poly, width, height)
    did_clamp = not _same(clamped, orig)
    candidates: list[tuple[list, str]] = []
    hull = _convex_hull(clamped)
    if len(hull) >= 3:
        candidates.append((hull, "hull_refit"))
    xs = [p[0] for p in clamped]
    ys = [p[1] for p in clamped]
    if (max(xs) - min(xs)) >= MIN_BBOX_SIDE and (max(ys) - min(ys)) >= MIN_BBOX_SIDE:
        candidates.append((
            [[min(xs), min(ys)], [max(xs), min(ys)],
             [max(xs), max(ys)], [min(xs), max(ys)]],
            "bbox_refit",
        ))
    for cand, base in candidates:
        if _same(cand, orig):
            continue  # unchanged — the original polygon was already valid
        ok, _ = polygon_valid(cand, width, height)
        if ok and not has_self_intersection(cand):
            strategy = ("clamp+" if did_clamp else "") + base
            return [[float(x), float(y)] for x, y in cand], strategy
    return None, None