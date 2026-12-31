import type { RefObject } from 'react'
import { useAnnotationStore } from '../stores/annotationStore'
import type { StageHandle } from '../canvas/AnnotationStage'
import type { Tool } from '../types'

interface Props {
  stageRef: RefObject<StageHandle | null>
  hasSelection: boolean
  onExport: () => void
}

export function Toolbar({ stageRef, hasSelection, onExport }: Props) {
  const tool = useAnnotationStore((s) => s.tool)
  const setTool = useAnnotationStore((s) => s.setTool)
  const undo = useAnnotationStore((s) => s.undo)
  const redo = useAnnotationStore((s) => s.redo)
  const canUndo = useAnnotationStore((s) => s.undoStack.length > 0)
  const canRedo = useAnnotationStore((s) => s.redoStack.length > 0)
  const showLabels = useAnnotationStore((s) => s.showLabels)
  const toggleLabels = useAnnotationStore((s) => s.toggleLabels)
  const showAnnotations = useAnnotationStore((s) => s.showAnnotations)
  const toggleVisibility = useAnnotationStore((s) => s.toggleVisibility)
  const selectRelative = useAnnotationStore((s) => s.selectRelative)
  const deleteAnnotation = useAnnotationStore((s) => s.deleteAnnotation)
  const selectedId = useAnnotationStore((s) => s.selectedId)
  const flush = useAnnotationStore((s) => s.flush)

  const tools: { id: Tool; label: string; key: string; title: string }[] = [
    { id: 'select', label: 'V', key: 'v', title: 'Select / move (V)' },
    { id: 'rect', label: 'R', key: 'r', title: 'Rectangle annotation (R)' },
    { id: 'polygon', label: 'P', key: 'p', title: 'Polygon annotation (P) — click vertices, Enter/double-click to close' },
  ]

  return (
    <div className="toolbar">
      <div className="tool-group">
        {tools.map((t) => (
          <button
            key={t.id}
            className={`btn tool-btn ${tool === t.id ? 'active' : ''}`}
            onClick={() => setTool(t.id)}
            title={t.title}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="tool-group">
        <button className="btn" onClick={() => stageRef.current?.zoomOut()} title="Zoom out">
          −
        </button>
        <button className="btn" onClick={() => stageRef.current?.zoomIn()} title="Zoom in">
          +
        </button>
        <button className="btn" onClick={() => stageRef.current?.fit()} title="Fit image to viewport">
          Fit
        </button>
      </div>
      <div className="tool-group">
        <button className="btn" onClick={undo} disabled={!canUndo} title="Undo (Ctrl+Z)">
          ↶
        </button>
        <button className="btn" onClick={redo} disabled={!canRedo} title="Redo (Ctrl+Shift+Z)">
          ↷
        </button>
      </div>
      <div className="tool-group">
        <button className="btn" onClick={() => selectRelative(-1)} title="Previous annotation">
          ↑ Prev
        </button>
        <button className="btn" onClick={() => selectRelative(1)} title="Next annotation">
          ↓ Next
        </button>
        <button
          className="btn danger"
          disabled={!hasSelection || !selectedId}
          onClick={() => selectedId && deleteAnnotation(selectedId)}
          title="Delete selected annotation (Del)"
        >
          Delete
        </button>
      </div>
      <div className="tool-group">
        <button
          className={`btn ${showAnnotations ? '' : 'muted-btn'}`}
          onClick={toggleVisibility}
          title="Toggle annotation visibility"
        >
          {showAnnotations ? '👁 Hide' : '👁 Show'}
        </button>
        <button
          className={`btn ${showLabels ? '' : 'muted-btn'}`}
          onClick={toggleLabels}
          title="Toggle annotation ID labels"
        >
          # IDs
        </button>
      </div>
      <div className="tool-group">
        <button className="btn" onClick={() => void flush()} title="Save now (Ctrl+S)">
          Save
        </button>
        <button className="btn primary" onClick={onExport} title="Export master annotation JSON for this project">
          Export JSON
        </button>
      </div>
    </div>
  )
}