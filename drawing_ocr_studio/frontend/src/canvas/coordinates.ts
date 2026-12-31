/**
 * Pure coordinate transformation helpers.
 *
 * All annotation geometry is stored in ORIGINAL IMAGE coordinates.
 * ViewTransform maps image space -> viewport (stage) space:
 *   viewport = image * scale + offset
 */

export type Pt = [number, number]

export interface ViewTransform {
  /** Uniform zoom scale */
  scale: number
  /** Stage translation in viewport pixels */
  x: number
  y: number
}

export interface BBox {
  minX: number
  minY: number
  maxX: number
  maxY: number
}

export function imageToViewport(p: Pt, v: ViewTransform): Pt {
  return [p[0] * v.scale + v.x, p[1] * v.scale + v.y]
}

export function viewportToImage(p: Pt, v: ViewTransform): Pt {
  return [(p[0] - v.x) / v.scale, (p[1] - v.y) / v.scale]
}

export function transformPolygon(poly: Pt[], v: ViewTransform): Pt[] {
  return poly.map((p) => imageToViewport(p, v))
}

export function polygonBounds(poly: Pt[]): BBox {
  let minX = Infinity
  let minY = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  for (const [x, y] of poly) {
    if (x < minX) minX = x
    if (y < minY) minY = y
    if (x > maxX) maxX = x
    if (y > maxY) maxY = y
  }
  if (poly.length === 0) {
    return { minX: 0, minY: 0, maxX: 0, maxY: 0 }
  }
  return { minX, minY, maxX, maxY }
}

export function bboxToPolygon(b: BBox): Pt[] {
  return [
    [b.minX, b.minY],
    [b.maxX, b.minY],
    [b.maxX, b.maxY],
    [b.minX, b.maxY],
  ]
}

export function bboxFromPoints(a: Pt, b: Pt): BBox {
  return {
    minX: Math.min(a[0], b[0]),
    minY: Math.min(a[1], b[1]),
    maxX: Math.max(a[0], b[0]),
    maxY: Math.max(a[1], b[1]),
  }
}

export function movePolygon(poly: Pt[], dx: number, dy: number): Pt[] {
  return poly.map(([x, y]) => [x + dx, y + dy] as Pt)
}

export function clampPointToImage(p: Pt, width: number, height: number): Pt {
  return [
    Math.min(Math.max(p[0], 0), width),
    Math.min(Math.max(p[1], 0), height),
  ]
}

export function pointInPolygon(pt: Pt, poly: Pt[]): boolean {
  // Ray casting algorithm.
  let inside = false
  const [x, y] = pt
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i]
    const [xj, yj] = poly[j]
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi
    if (intersect) inside = !inside
  }
  return inside
}

export function polygonCentroid(poly: Pt[]): Pt {
  if (poly.length === 0) return [0, 0]
  let sx = 0
  let sy = 0
  for (const [x, y] of poly) {
    sx += x
    sy += y
  }
  return [sx / poly.length, sy / poly.length]
}

/**
 * Zoom around a fixed viewport point (cursor position) so that the image
 * point under the cursor stays under the cursor.
 * Returns the new ViewTransform.
 */
export function zoomAround(
  v: ViewTransform,
  cursorViewport: Pt,
  newScale: number
): ViewTransform {
  const imagePt = viewportToImage(cursorViewport, v)
  return {
    scale: newScale,
    x: cursorViewport[0] - imagePt[0] * newScale,
    y: cursorViewport[1] - imagePt[1] * newScale,
  }
}

/** Fit an image of size (imgW, imgH) into a viewport of (viewW, viewH). */
export function fitTransform(
  imgW: number,
  imgH: number,
  viewW: number,
  viewH: number,
  padding = 24
): ViewTransform {
  const scale = Math.min(
    (viewW - padding * 2) / imgW,
    (viewH - padding * 2) / imgH
  )
  const clamped = Math.max(Math.min(scale, 4), 0.02)
  return {
    scale: clamped,
    x: (viewW - imgW * clamped) / 2,
    y: (viewH - imgH * clamped) / 2,
  }
}

/** Euclidean distance between two points. */
export function dist(a: Pt, b: Pt): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1])
}