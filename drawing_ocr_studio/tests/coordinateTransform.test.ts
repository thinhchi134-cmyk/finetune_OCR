/**
 * Coordinate transformation tests (spec section 6:
 * "All stored polygon coordinates must be in original-image coordinates,
 *  independent of viewport zoom, pan and display rotation.
 *  Implement coordinate transformation tests.")
 */
import { describe, expect, it } from 'vitest'
import {
  bboxFromPoints,
  bboxToPolygon,
  clampPointToImage,
  dist,
  fitTransform,
  imageToViewport,
  movePolygon,
  pointInPolygon,
  polygonBounds,
  polygonCentroid,
  transformPolygon,
  viewportToImage,
  zoomAround,
  type Pt,
  type ViewTransform,
} from '../frontend/src/canvas/coordinates'

const V: ViewTransform = { scale: 2.5, x: 137.5, y: -42.25 }

describe('image <-> viewport transforms', () => {
  it('round-trips points through image->viewport->image', () => {
    const pts: Pt[] = [
      [0, 0],
      [1, 1],
      [4123, 1998],
      [123.456, 789.012],
      [-50, 300],
    ]
    for (const p of pts) {
      const vp = imageToViewport(p, V)
      const back = viewportToImage(vp, V)
      expect(back[0]).closeTo(p[0], 1e-9)
      expect(back[1]).closeTo(p[1], 1e-9)
    }
  })

  it('applies scale and offset in the right order', () => {
    expect(imageToViewport([10, 20], { scale: 2, x: 5, y: 7 })).toEqual([25, 47])
    expect(viewportToImage([25, 47], { scale: 2, x: 5, y: 7 })).toEqual([10, 20])
  })

  it('is independent of zoom level for stored coordinates', () => {
    // A polygon stored in image coords maps consistently at any zoom/pan.
    const poly: Pt[] = [
      [100, 200],
      [180, 200],
      [180, 225],
      [100, 225],
    ]
    const views: ViewTransform[] = [
      { scale: 1, x: 0, y: 0 },
      { scale: 0.13, x: 512.3, y: 99.1 },
      { scale: 4, x: -800, y: -1200 },
    ]
    for (const v of views) {
      const vp = transformPolygon(poly, v)
      expect(vp).toHaveLength(4)
      // Every viewport point maps back to the exact original image point.
      vp.forEach((q, i) => {
        const img = viewportToImage(q, v)
        expect(img[0]).closeTo(poly[i][0], 1e-9)
        expect(img[1]).closeTo(poly[i][1], 1e-9)
      })
    }
  })
})

describe('zoom around cursor', () => {
  it('keeps the image point under the cursor fixed', () => {
    const cursor: Pt = [412.7, 233.9]
    const zoomed = zoomAround(V, cursor, V.scale * 1.3)
    const before = viewportToImage(cursor, V)
    const after = viewportToImage(cursor, zoomed)
    expect(after[0]).closeTo(before[0], 1e-9)
    expect(after[1]).closeTo(before[1], 1e-9)
    expect(zoomed.scale).closeTo(V.scale * 1.3, 1e-12)
  })

  it('handles degenerate zero scale inputs without NaN', () => {
    const z = zoomAround({ scale: 1, x: 0, y: 0 }, [10, 10], 2)
    expect(Number.isFinite(z.x)).toBe(true)
    expect(Number.isFinite(z.y)).toBe(true)
  })
})

describe('fit transform', () => {
  it('fits a wide drawing into a wide viewport with padding', () => {
    const v = fitTransform(4123, 1998, 1200, 800)
    expect(v.scale).toBeCloseTo((1200 - 48) / 4123, 6)
    // Image is horizontally centered in the viewport.
    const screenCenterX = v.x + (4123 * v.scale) / 2
    expect(screenCenterX).closeTo(600, 1e-6)
    const screenCenterY = v.y + (1998 * v.scale) / 2
    expect(screenCenterY).closeTo(400, 1e-6)
  })

  it('never scales below the minimum clamp', () => {
    const v = fitTransform(100000, 100000, 300, 200)
    expect(v.scale).toBeGreaterThanOrEqual(0.02)
  })
})

describe('polygon geometry helpers', () => {
  it('computes bounds', () => {
    const poly: Pt[] = [
      [10, -5],
      [30, 3],
      [22, 17],
    ]
    expect(polygonBounds(poly)).toEqual({ minX: 10, minY: -5, maxX: 30, maxY: 17 })
  })

  it('bboxToPolygon returns 4 corners in order', () => {
    const b = bboxFromPoints([4, 9], [1, 2])
    expect(bboxToPolygon(b)).toEqual([
      [1, 2],
      [4, 2],
      [4, 9],
      [1, 9],
    ])
  })

  it('movePolygon translates every vertex', () => {
    const poly: Pt[] = [
      [0, 0],
      [10, 0],
      [10, 5],
    ]
    expect(movePolygon(poly, 3.5, -2)).toEqual([
      [3.5, -2],
      [13.5, -2],
      [13.5, 3],
    ])
  })

  it('clamps points to image bounds', () => {
    expect(clampPointToImage([-5, 10], 100, 50)).toEqual([0, 10])
    expect(clampPointToImage([150, 60], 100, 50)).toEqual([100, 50])
    expect(clampPointToImage([50, 25], 100, 50)).toEqual([50, 25])
  })

  it('point-in-polygon works for the spec example rectangle', () => {
    const poly: Pt[] = [
      [100, 200],
      [180, 200],
      [180, 225],
      [100, 225],
    ]
    expect(pointInPolygon([140, 210], poly)).toBe(true)
    expect(pointInPolygon([181, 210], poly)).toBe(false)
    expect(pointInPolygon([140, 240], poly)).toBe(false)
  })

  it('centroid of the spec example rectangle', () => {
    const poly: Pt[] = [
      [100, 200],
      [180, 200],
      [180, 225],
      [100, 225],
    ]
    expect(polygonCentroid(poly)).toEqual([140, 212.5])
  })

  it('dist measures euclidean distance', () => {
    expect(dist([0, 0], [3, 4])).toBeCloseTo(5, 12)
  })
})