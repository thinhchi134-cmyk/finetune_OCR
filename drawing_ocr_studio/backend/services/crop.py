"""Rectified text-crop extraction (perspective warp at original available resolution)."""
from __future__ import annotations

import cv2
import numpy as np


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL — robust at ANY rotation angle.

    The classic sum/diff heuristic degenerates near ±45°: opposite corners
    then have near-equal sums AND near-equal diffs, so two slots collapse
    onto the same point and the perspective warp returns a white/garbage
    crop (real case: a −45.5° text polygon, ann-001166). Instead sort by
    angle around the centroid — a simple cycle for convex quads at any
    rotation — then rotate the cycle to start at the top-left-most corner.
    The cycle direction (clockwise in image coords) matches the dst
    rectangle, so the warp stays a pure rotation+scale (no mirroring).
    """
    pts = np.asarray(pts, dtype="float32")
    center = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(ang, kind="stable")]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def _dedup(pts: np.ndarray, eps: float = 0.5) -> np.ndarray:
    """Drop vertices closer than ``eps`` px (duplicate-corner polygons from
    OCR proposals / vertex drags used to collapse the perspective warp and
    produce blank crops)."""
    out: list[np.ndarray] = []
    for p in pts:
        if not any(float(np.linalg.norm(p - q)) < eps for q in out):
            out.append(p)
    return np.asarray(out, dtype="float32")


def _is_convex_cycle(quad: np.ndarray) -> bool:
    """True when the cyclic vertex order is a simple (non-crossing) convex loop."""
    n = len(quad)
    signs = set()
    for i in range(n):
        a, b, c = quad[i], quad[(i + 1) % n], quad[(i + 2) % n]
        cr = float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        if abs(cr) > 1e-6:
            signs.add(cr > 0)
    return len(signs) <= 1


def polygon_to_quad(polygon: list[list[float]]) -> np.ndarray:
    """Return 4 corner points (TL, TR, BR, BL) of the rectified region.

    Robustness chain: dedup near-identical vertices → for 4 distinct convex
    points keep the exact quad (true perspective rectification); otherwise
    (concave quad, 3 points, >4 points) fall back to the minimum-area
    enclosing rectangle. Fewer than 3 distinct vertices is degenerate.
    """
    pts = _dedup(np.asarray(polygon, dtype="float32"))
    if len(pts) < 3:
        raise ValueError(
            "degenerate polygon: fewer than 3 distinct vertices "
            f"(got {len(pts)} after dedup)")
    if len(pts) == 4:
        quad = _order_points(pts)
        if _is_convex_cycle(quad):
            return quad
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    return _order_points(box.astype("float32"))


def extract_crop(
    image_bgr: np.ndarray, polygon: list[list[float]], orientation: int = 0
) -> np.ndarray:
    """Perspective-rectify the region inside `polygon` to an axis-aligned crop.

    The crop keeps the original resolution of the region (no resizing).
    `orientation` (0/90/180/270 degrees) rotates the result to the reading orientation.
    """
    h_img, w_img = image_bgr.shape[:2]
    quad = polygon_to_quad(polygon)
    quad[:, 0] = np.clip(quad[:, 0], 0, w_img - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h_img - 1)

    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    width = max(width, 1)
    height = max(height, 1)
    # Cap absurd crops caused by degenerate polygons.
    width = min(width, w_img)
    height = min(height, h_img)

    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    crop = cv2.warpPerspective(image_bgr, matrix, (width, height))

    if orientation in (90, 270):
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE if orientation == 90 else cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif orientation == 180:
        crop = cv2.rotate(crop, cv2.ROTATE_180)
    return crop


def encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Failed to encode crop as PNG")
    return buf.tobytes()