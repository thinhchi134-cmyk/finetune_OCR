import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react'
import { Stage, Layer, Image as KImage, Line, Circle, Text, Group } from 'react-konva'
import type { Annotation, ImageMeta, Pt, Tool } from '../types'
import {
  bboxFromPoints,
  bboxToPolygon,
  clampPointToImage,
  dist,
  fitTransform,
  viewportToImage,
  zoomAround,
  type ViewTransform,
} from './coordinates'
import { useUiStore } from '../stores/uiStore'

export interface StageHandle {
  zoomIn: () => void
  zoomOut: () => void
  fit: () => void
}

interface Props {
  image: ImageMeta
  annotations: Annotation[]
  selectedId: string | null
  tool: Tool
  showLabels: boolean
  showAnnotations: boolean
  spacePressed: boolean
  fitSignal: number
  onSelect: (id: string | null) => void
  onCreate: (polygon: Pt[]) => void
  onMoveStart: (id: string) => void
  onBeginTransform: () => void
  onUpdatePolygon: (id: string, polygon: Pt[]) => void
  onDraftStateChange?: (active: boolean) => void
}

const STATUS_COLORS: Record<string, string> = {
  reviewed: '#22c55e',
  proposed: '#f59e0b',
  ignored: '#94a3b8',
  rejected: '#ef4444',
}

const MIN_ZOOM = 0.02
const MAX_ZOOM = 8
const CLOSE_RADIUS_PX = 10
const MIN_RECT_PX = 3

function useImageElement(src: string | null) {
  const [el, setEl] = useState<HTMLImageElement | null>(null)
  useEffect(() => {
    if (!src) {
      setEl(null)
      return
    }
    const img = new Image()
    img.onload = () => setEl(img)
    img.onerror = () => setEl(null)
    img.src = src
    return () => {
      img.onload = null
      img.onerror = null
    }
  }, [src])
  return el
}

export const AnnotationStage = forwardRef<StageHandle, Props>(function AnnotationStage(
  {
    image,
    annotations,
    selectedId,
    tool,
    showLabels,
    showAnnotations,
    spacePressed,
    fitSignal,
    onSelect,
    onCreate,
    onMoveStart,
    onBeginTransform,
    onUpdatePolygon,
    onDraftStateChange,
  },
  ref
) {
  const containerRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<any>(null)
  const [size, setSize] = useState({ w: 800, h: 600 })
  const [view, setView] = useState<ViewTransform>({ scale: 1, x: 0, y: 0 })
  const [draftPoly, setDraftPoly] = useState<Pt[] | null>(null)
  const [rectDraft, setRectDraft] = useState<{ a: Pt; b: Pt } | null>(null)
  // Ref is the source of truth for in-progress vertices: event-handler
  // closures can lag behind state, the ref never does.
  const draftRef = useRef<Pt[]>([])
  const lastClicksRef = useRef<Pt[]>([])

  const dragState = useRef<{
    mode: 'none' | 'pan' | 'move' | 'rect'
    startImage: Pt
    startView?: ViewTransform
    basePolygon?: Pt[]
    movedId?: string
  }>({ mode: 'none', startImage: [0, 0] })

  const imgEl = useImageElement(`/api/images/${image.id}/file`)
  const setUiCursor = useUiStore((s) => s.setCursor)
  const setUiZoom = useUiStore((s) => s.setZoom)

  // Observe container size.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver((entries) => {
      const r = entries[0].contentRect
      setSize({ w: Math.max(r.width, 50), h: Math.max(r.height, 50) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const fit = useCallback(() => {
    setView(fitTransform(image.width, image.height, size.w, size.h))
    userAdjusted.current = false
  }, [image.width, image.height, size.w, size.h])

  const userAdjusted = useRef(false)

  // Fit when a new image is loaded, when fit is requested, or when the
  // container is first measured (as long as the user has not panned/zoomed).
  useEffect(() => {
    userAdjusted.current = false
    fit()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image.id, fitSignal])

  useEffect(() => {
    if (!userAdjusted.current) fit()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size.w, size.h])

  const markAdjusted = useCallback(() => {
    userAdjusted.current = true
  }, [])

  useEffect(() => {
    setUiZoom(view.scale)
  }, [view.scale, setUiZoom])

  const toImage = useCallback(
    (viewportPt: Pt): Pt => viewportToImage(viewportPt, view),
    [view]
  )

  const stagePointer = (): Pt | null => {
    const stage = stageRef.current
    if (!stage) return null
    const p = stage.getPointerPosition()
    return p ? [p.x, p.y] : null
  }

  const zoomBy = useCallback(
    (factor: number) => {
      markAdjusted()
      setView((v) => {
        const newScale = Math.min(Math.max(v.scale * factor, MIN_ZOOM), MAX_ZOOM)
        return zoomAround(v, [size.w / 2, size.h / 2], newScale)
      })
    },
    [size.w, size.h, markAdjusted]
  )

  useImperativeHandle(ref, () => ({
    zoomIn: () => zoomBy(1.25),
    zoomOut: () => zoomBy(0.8),
    fit,
  }))

  // Native wheel listener (non-passive) for zoom around cursor.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      markAdjusted()
      const rect = el.getBoundingClientRect()
      const cursor: Pt = [e.clientX - rect.left, e.clientY - rect.top]
      const factor = e.deltaY < 0 ? 1.1 : 1 / 1.1
      setView((v) => {
        const newScale = Math.min(Math.max(v.scale * factor, MIN_ZOOM), MAX_ZOOM)
        return zoomAround(v, cursor, newScale)
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [markAdjusted])

  // Draft keyboard handling (capture phase, wins over page-level shortcuts).
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const draft = draftRef.current
      if (draft.length === 0 && !rectDraft) return
      if (e.key === 'Escape') {
        e.stopPropagation()
        e.preventDefault()
        draftRef.current = []
        setDraftPoly(null)
        onDraftStateChange?.(false)
      } else if (e.key === 'Enter' && draft.length >= 3) {
        e.stopPropagation()
        e.preventDefault()
        onCreate(draft)
        draftRef.current = []
        setDraftPoly(null)
        onDraftStateChange?.(false)
      } else if ((e.key === 'Backspace' || e.key === 'Delete') && draft.length > 0) {
        e.stopPropagation()
        e.preventDefault()
        const next = draft.length > 1 ? draft.slice(0, -1) : []
        draftRef.current = next
        setDraftPoly(next.length ? next : null)
      }
    }
    window.addEventListener('keydown', onKeyDown, true)
    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [rectDraft, onCreate, onDraftStateChange])

  const finishRect = (a: Pt, b: Pt) => {
    const bbox = bboxFromPoints(a, b)
    const wPx = (bbox.maxX - bbox.minX) * view.scale
    const hPx = (bbox.maxY - bbox.minY) * view.scale
    if (wPx >= MIN_RECT_PX && hPx >= MIN_RECT_PX) {
      onCreate(bboxToPolygon(bbox))
    }
    setRectDraft(null)
  }

  const closeDraft = (points: Pt[]) => {
    // Merge vertices that collapsed onto each other (e.g. closing double-click).
    let pts = points.filter((p, i, arr) => i === 0 || dist(p, arr[i - 1]) > 0.5)
    if (pts.length >= 2 && dist(pts[0], pts[pts.length - 1]) < 1e-6) {
      pts = pts.slice(0, -1)
    }
    if (pts.length >= 3) {
      onCreate(pts)
    }
    draftRef.current = []
    setDraftPoly(null)
    onDraftStateChange?.(false)
  }

  const handleMouseDown = (e: any) => {
    const ptr = stagePointer()
    if (!ptr) return
    const target = e.target
    const targetName = (target?.getName?.() ?? '') as string
    // Vertex handles are dragged by Konva directly; do not pan/deselect.
    if (targetName.startsWith('vertex:')) return
    lastClicksRef.current = [...lastClicksRef.current.slice(-2), ptr]
    // Vertex handles are dragged by Konva directly; do not pan/deselect.
    if (targetName.startsWith('vertex:')) return
    const imgPt = toImage(ptr)
    const konvaEvent = e.evt as MouseEvent
    const middleButton = konvaEvent.button === 1
    const panModifier = spacePressed || middleButton

    if (tool === 'polygon' && !panModifier) {
      // Click to add polygon vertex; click near first point closes.
      const draft = draftRef.current
      if (draft.length >= 3) {
        const firstScreen = draft[0]
        const d = dist(
          [firstScreen[0] * view.scale + view.x, firstScreen[1] * view.scale + view.y],
          ptr
        )
        if (d < CLOSE_RADIUS_PX) {
          closeDraft(draft)
          return
        }
      }
      const next = [...draft, clampPointToImage(imgPt, image.width, image.height)]
      draftRef.current = next
      setDraftPoly(next)
      onDraftStateChange?.(next.length > 0)
      return
    }

    if (tool === 'rect' && !panModifier) {
      dragState.current = {
        mode: 'rect',
        startImage: imgPt,
      }
      setRectDraft({ a: imgPt, b: imgPt })
      return
    }

    // Select tool (or pan modifier with any tool).
    const annId = targetName && !targetName.startsWith('vertex:') ? targetName : undefined
    if (!panModifier && annId && tool === 'select') {
      const ann = annotations.find((a) => a.annotation_id === annId)
      if (ann) {
        onSelect(annId)
        onMoveStart(annId)
        dragState.current = {
          mode: 'move',
          startImage: imgPt,
          basePolygon: ann.polygon,
          movedId: annId,
        }
        return
      }
    }
    if (!panModifier && !annId) {
      onSelect(null)
    }
    // Pan (space / middle button / dragging empty canvas in select mode).
    dragState.current = {
      mode: 'pan',
      startImage: imgPt,
      startView: { ...view },
    }
  }

  const handleMouseMove = () => {
    const ptr = stagePointer()
    if (!ptr) return
    const imgPt = toImage(ptr)
    setUiCursor([
      Math.round(imgPt[0]),
      Math.round(imgPt[1]),
    ])
    const st = dragState.current
    if (st.mode === 'pan' && st.startView) {
      const dx = ptr[0] - (st.startImage[0] * st.startView.scale + st.startView.x)
      const dy = ptr[1] - (st.startImage[1] * st.startView.scale + st.startView.y)
      setView({ scale: st.startView.scale, x: st.startView.x + dx, y: st.startView.y + dy })
      return
    }
    if (st.mode === 'rect') {
      const clamped = clampPointToImage(imgPt, image.width, image.height)
      setRectDraft({ a: st.startImage, b: clamped })
      return
    }
    if (st.mode === 'move' && st.movedId && st.basePolygon) {
      const dx = imgPt[0] - st.startImage[0]
      const dy = imgPt[1] - st.startImage[1]
      const moved = st.basePolygon.map(
        ([x, y]) => clampPointToImage([x + dx, y + dy], image.width, image.height) as Pt
      )
      onUpdatePolygon(st.movedId, moved)
    }
  }

  const handleMouseUp = () => {
    const st = dragState.current
    if (st.mode === 'rect' && rectDraft) {
      finishRect(rectDraft.a, rectDraft.b)
    }
    dragState.current = { mode: 'none', startImage: [0, 0] }
  }

  const handleDblClick = () => {
    if (tool !== 'polygon') return
    // Ignore browser dblclicks produced by two clicks that were far apart
    // (synthetic/accidental); only close when the last clicks were near.
    const clicks = lastClicksRef.current
    if (clicks.length >= 2 && dist(clicks[clicks.length - 1], clicks[clicks.length - 2]) > 8) {
      return
    }
    closeDraft(draftRef.current)
  }

  const handleVertexDragEnd = (annId: string, index: number) => {
    const ptr = stagePointer()
    if (!ptr) return
    const imgPt = clampPointToImage(toImage(ptr), image.width, image.height)
    const ann = annotations.find((a) => a.annotation_id === annId)
    if (!ann) return
    onBeginTransform()
    const polygon = ann.polygon.map((p, i) => (i === index ? imgPt : p)) as Pt[]
    onUpdatePolygon(annId, polygon)
  }

  const cursorStyle = spacePressed
    ? 'grab'
    : tool === 'rect' || tool === 'polygon'
      ? 'crosshair'
      : 'default'

  const inv = 1 / view.scale

  return (
    <div
      ref={containerRef}
      className="stage-container"
      style={{ cursor: cursorStyle, width: '100%', height: '100%', overflow: 'hidden' }}
    >
      <Stage
        ref={stageRef}
        width={size.w}
        height={size.h}
        scaleX={view.scale}
        scaleY={view.scale}
        x={view.x}
        y={view.y}
        pixelRatio={1}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onDblClick={handleDblClick}
        draggable={false}
      >
        <Layer>
          {imgEl && (
            <KImage
              image={imgEl}
              width={image.width}
              height={image.height}
              listening={false}
            />
          )}

          {showAnnotations &&
            annotations.map((ann) => {
              const color =
                ann.annotation_id === selectedId
                  ? '#3b82f6'
                  : STATUS_COLORS[ann.status] ?? '#eab308'
              return (
                <Group key={ann.annotation_id}>
                  <Line
                    closed
                    points={ann.polygon.flat()}
                    stroke={color}
                    strokeWidth={(ann.annotation_id === selectedId ? 2.5 : 1.6) * inv}
                    fill={color}
                    fillOpacity={ann.ignore ? 0.05 : 0.12}
                    opacity={ann.ignore ? 0.5 : 1}
                    dash={ann.status === 'proposed' ? [6 * inv, 4 * inv] : []}
                    hitStrokeWidth={8 * inv}
                    name={ann.annotation_id}
                    listening={tool === 'select' || tool === 'rect' || tool === 'polygon'}
                  />
                  {showLabels && (
                    <Text
                      text={ann.annotation_id.replace('ann-', '#')}
                      x={ann.polygon[0][0]}
                      y={ann.polygon[0][1] - 16 * inv}
                      fontSize={12 * inv}
                      fill={color}
                      fontStyle="bold"
                      listening={false}
                    />
                  )}
                  {ann.annotation_id === selectedId &&
                    tool === 'select' &&
                    ann.polygon.map((p, i) => (
                      <Circle
                        key={i}
                        name={`vertex:${ann.annotation_id}:${i}`}
                        x={p[0]}
                        y={p[1]}
                        radius={5 * inv}
                        fill="#ffffff"
                        stroke="#3b82f6"
                        strokeWidth={1.5 * inv}
                        draggable
                        onMouseEnter={(e) => {
                          const container = containerRef.current
                          if (container) container.style.cursor = 'move'
                          e.cancelBubble = true
                        }}
                        onMouseLeave={() => {
                          const container = containerRef.current
                          if (container) container.style.cursor = 'default'
                        }}
                        onDragEnd={() => handleVertexDragEnd(ann.annotation_id, i)}
                      />
                    ))}
                </Group>
              )
            })}

          {/* Rectangle draft */}
          {rectDraft && (
            <Line
              closed
              points={bboxToPolygon(bboxFromPoints(rectDraft.a, rectDraft.b)).flat()}
              stroke="#38bdf8"
              strokeWidth={1.5 * inv}
              dash={[6 * inv, 4 * inv]}
              fill="#38bdf8"
              fillOpacity={0.1}
              listening={false}
            />
          )}

          {/* Polygon draft */}
          {draftPoly && draftPoly.length > 0 && (
            <Group listening={false}>
              <Line
                closed={draftPoly.length >= 3}
                points={draftPoly.flat()}
                stroke="#38bdf8"
                strokeWidth={1.5 * inv}
                dash={[6 * inv, 4 * inv]}
                fill="#38bdf8"
                fillOpacity={0.1}
              />
              {draftPoly.map((p, i) => (
                <Circle
                  key={i}
                  x={p[0]}
                  y={p[1]}
                  radius={(i === 0 ? 6 : 4) * inv}
                  fill={i === 0 ? '#38bdf8' : '#ffffff'}
                  stroke="#0ea5e9"
                  strokeWidth={1.5 * inv}
                />
              ))}
            </Group>
          )}
        </Layer>
      </Stage>
    </div>
  )
})