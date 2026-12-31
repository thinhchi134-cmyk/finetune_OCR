"""Phase 06F bugfix tests: rectified crop ordering at arbitrary rotations.

The old sum/diff TL-TR-BR-BL heuristic in ``crop._order_points`` degenerates
near ±45° (opposite corners get near-equal sums AND diffs → two slots collapse
onto one point → the perspective warp returns a white/garbage crop). Real
case: ann-001166, a −45.5° text polygon on an engineering drawing.
"""
from __future__ import annotations

import cv2
import numpy as np

from backend.services.crop import _order_points, extract_crop, polygon_to_quad

# The exact polygon that produced the white crop (ann-001166, 3480×3348 drawing).
ANN_001166_POLY = [
    [2541.0050767164926, 923.5064997405776],
    [2477.4519020878924, 988.2179078093368],
    [2459.7982424688366, 964.2942963414926],
    [2524.528327738707, 909.3876470710302],
]


def _old_heuristic(pts: np.ndarray) -> np.ndarray:
    """The buggy classic ordering, kept to prove the fixture catches it."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def _distinct(rows: np.ndarray) -> bool:
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if np.allclose(rows[i], rows[j]):
                return False
    return True


def test_old_heuristic_degenerates_on_45deg_polygon():
    """The ann-001166 fixture MUST collapse under the old algorithm."""
    old = _old_heuristic(np.asarray(ANN_001166_POLY, dtype="float32"))
    assert not _distinct(old), "fixture no longer reproduces the old bug"


def test_order_points_45deg_is_robust():
    quad = polygon_to_quad(ANN_001166_POLY)
    assert _distinct(quad)
    # Cycle starts at the top-left-most corner (min x+y).
    sums = np.asarray(ANN_001166_POLY).sum(axis=1)
    assert np.isclose(quad[0].sum(), sums.min())


def _bar_fixture():
    """White 200×200 image with a dark bar at −45° + its corner polygon."""
    img = np.full((200, 200, 3), 255, np.uint8)
    c = np.array([100.0, 100.0])
    u = np.array([np.cos(-np.pi / 4), np.sin(-np.pi / 4)])  # long axis
    v = np.array([-u[1], u[0]])  # short axis
    a, b = c - u * 45, c + u * 45  # bar ends, half-thickness 12
    cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
             (40, 40, 40), 24)
    poly = [[*(c - u * 45 - v * 12)], [*(c + u * 45 - v * 12)],
            [*(c + u * 45 + v * 12)], [*(c - u * 45 + v * 12)]]
    return img, poly


def test_extract_crop_rotated_bar_has_content():
    img, poly = _bar_fixture()
    crop = extract_crop(img, poly, 0)
    # Old code: white/garbage (degenerate warp). Fixed: the bar fills the crop.
    # A perfectly symmetric ±45° bar has an inherent 90° ambiguity (which end
    # is "top-left") — the orientation control resolves it in the UI, so the
    # test accepts either axis as long as the crop IS the bar, not white.
    h, w = crop.shape[:2]
    assert 89 <= max(h, w) <= 91 and 22 <= min(h, w) <= 25, crop.shape
    dark = (crop.mean(axis=2) < 160).mean()
    assert dark > 0.6, f"crop looks blank: dark={dark:.3f}"


def test_extract_crop_axis_aligned_unchanged():
    img = np.full((64, 64, 3), 255, np.uint8)
    # Dark region LARGER than the quad: the warp maps the quad border onto the
    # crop border, so half-pixel sampling at the edges must not matter.
    img[8:32, 8:52] = (30, 30, 30)
    crop = extract_crop(img, [[10, 10], [50, 10], [50, 30], [10, 30]], 0)
    assert crop.shape[:2] == (20, 40)
    assert (crop.mean(axis=2) < 160).mean() > 0.95


def test_extract_crop_orientation_rotates():
    img, poly = _bar_fixture()
    base = extract_crop(img, poly, 0)
    rot90 = extract_crop(img, poly, 90)
    assert rot90.shape[:2] == base.shape[:2][::-1]
    rot180 = extract_crop(img, poly, 180)
    assert rot180.shape == base.shape


# --- duplicate-vertex polygons (real case: OCR proposal ann-000234 stored a
# triangle as 4 points with two identical corners → degenerate warp → blank)

ANN_000234_POLY = [
    [1453.6, 2436.0],
    [1453.6, 2436.0],  # exact duplicate of the first vertex
    [1471.6, 2455.0],
    [1454.6, 2471.0],
]


def test_polygon_to_quad_dedups_duplicate_vertex():
    from backend.services.crop import polygon_to_quad
    quad = polygon_to_quad(ANN_000234_POLY)
    assert _distinct(quad)


def test_extract_crop_duplicate_vertex_polygon_has_content():
    img = np.full((100, 100, 3), 255, np.uint8)
    img[20:60, 20:60] = (30, 30, 30)
    crop = extract_crop(img, [[20, 20], [20, 20], [60, 20], [20, 60]], 0)
    assert (crop.mean(axis=2) < 160).mean() > 0.5


def test_extract_crop_degenerate_polygon_raises():
    import pytest
    with pytest.raises(ValueError):
        extract_crop(np.full((50, 50, 3), 255, np.uint8),
                     [[10, 10], [10, 10], [10, 10]], 0)


def test_extract_crop_concave_quad_falls_back_to_min_area_rect():
    from backend.services.crop import _is_convex_cycle, polygon_to_quad
    img = np.full((100, 100, 3), 255, np.uint8)
    img[20:60, 20:60] = (30, 30, 30)
    # concave (dart) quad over part of the dark square
    concave = [[20, 20], [60, 20], [30, 45], [20, 60]]
    # sanity: the stored order really is concave
    pts = np.asarray(concave, dtype="float32")
    assert not _is_convex_cycle(pts)
    quad = polygon_to_quad(concave)
    assert _distinct(quad) and _is_convex_cycle(quad)  # fallback yields a box
    crop = extract_crop(img, concave, 0)
    assert crop.size > 0
    assert (crop.mean(axis=2) < 160).mean() > 0.2