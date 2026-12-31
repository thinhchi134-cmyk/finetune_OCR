import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { AnnotationStage, type StageHandle } from '../canvas/AnnotationStage'
import { AnnotationInspector } from '../components/AnnotationInspector'
import { AutoAnnotatePanel } from '../components/AutoAnnotatePanel'
import { ReviewPanel } from '../components/ReviewPanel'
import { DrawingListSidebar } from '../components/DrawingListSidebar'
import { StatusBar } from '../components/StatusBar'
import { Toolbar } from '../components/Toolbar'
import { useAnnotationStore } from '../stores/annotationStore'
import { useOcrStore } from '../stores/ocrStore'
import { useWorkspaceStore } from '../stores/workspaceStore'
import type { Pt } from '../types'

function isTypingTarget(e: KeyboardEvent): boolean {
  const el = e.target as HTMLElement | null
  if (!el) return false
  const tag = el.tagName
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    el.isContentEditable === true
  )
}

export function WorkspacePage() {
  const { projectId } = useParams<{ projectId: string }>()
  const project = useWorkspaceStore((s) => s.project)
  const loadProject = useWorkspaceStore((s) => s.loadProject)
  const image = useWorkspaceStore((s) =>
    s.images.find((im) => im.id === s.selectedImageId) ?? null
  )

  const ann = useAnnotationStore()
  const stageRef = useRef<StageHandle>(null)
  const [spacePressed, setSpacePressed] = useState(false)
  const [rightTab, setRightTab] = useState<'inspect' | 'auto' | 'review'>('inspect')
  const selectedImageId = useWorkspaceStore((s) => s.selectedImageId)
  const autosaveTimer = useRef<number | null>(null)

  useEffect(() => {
    if (projectId) void loadProject(projectId)
  }, [projectId, loadProject])

  // Phase 03: OCR capabilities once; per-image job resume + review summary.
  useEffect(() => {
    void useOcrStore.getState().loadCapabilities()
  }, [])

  useEffect(() => {
    if (!selectedImageId) {
      useOcrStore.setState({ summary: null, job: null, jobImageId: null })
      return
    }
    void useOcrStore.getState().resumeIfActive(selectedImageId)
    void useOcrStore.getState().loadSummary(selectedImageId)
  }, [selectedImageId])

  // Flush pending autosave when leaving the page.
  useEffect(() => {
    return () => {
      void useAnnotationStore.getState().flush()
    }
  }, [])

  // Debounced autosave.
  useEffect(() => {
    if (ann.saveState !== 'dirty') return
    if (autosaveTimer.current) window.clearTimeout(autosaveTimer.current)
    autosaveTimer.current = window.setTimeout(() => {
      void useAnnotationStore.getState().flush()
    }, 800)
    return () => {
      if (autosaveTimer.current) window.clearTimeout(autosaveTimer.current)
    }
  }, [ann.saveState, ann.annotations, ann.dirtyIds])

  // Warn before closing with unsaved changes.
  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      const s = useAnnotationStore.getState()
      if (s.saveState === 'dirty' || s.saveState === 'saving') {
        e.preventDefault()
        e.returnValue = ''
      }
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [])

  const focusTranscription = useCallback(() => {
    window.setTimeout(() => {
      const el = document.querySelector<HTMLTextAreaElement>('.transcription-input')
      el?.focus()
    }, 30)
  }, [])

  const handleCreate = useCallback(
    (polygon: Pt[]) => {
      useAnnotationStore.getState().addAnnotation(polygon)
      focusTranscription()
    },
    [focusTranscription]
  )

  const handleExport = useCallback(() => {
    if (!projectId) return
    void useAnnotationStore.getState().flush().then(() => {
      const a = document.createElement('a')
      a.href = `/api/projects/${projectId}/export/master_annotations.json`
      a.download = `master_annotations_${projectId}.json`
      document.body.appendChild(a)
      a.click()
      a.remove()
    })
  }, [projectId])

  // Global keyboard shortcuts (canvas shortcuts disabled while typing).
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (isTypingTarget(e)) {
        // Ctrl+Enter inside the transcription box: save & select next.
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
          e.preventDefault()
          void (async () => {
            await useAnnotationStore.getState().flush()
            useAnnotationStore.getState().selectRelative(1)
          })()
        }
        return
      }
      const store = useAnnotationStore.getState()
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) store.redo()
        else store.undo()
        return
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault()
        store.redo()
        return
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault()
        void store.flush()
        return
      }
      switch (e.key) {
        case 'v':
        case 'V':
          store.setTool('select')
          break
        case 'r':
        case 'R':
          store.setTool('rect')
          break
        case 'p':
        case 'P':
          store.setTool('polygon')
          break
        case ' ':
          e.preventDefault()
          setSpacePressed(true)
          break
        case 'Delete':
        case 'Backspace':
          if (store.selectedId) {
            e.preventDefault()
            store.deleteAnnotation(store.selectedId)
          }
          break
        case 'Enter':
          e.preventDefault()
          void (async () => {
            await store.flush()
            // Shift+Enter: save and go to the previous annotation.
            store.selectRelative(e.shiftKey ? -1 : 1)
          })()
          break
        case 'n':
        case 'N':
          store.selectRelative(1)
          break
        case 'u':
        case 'U':
          if (store.selectedId) {
            e.preventDefault()
            void useOcrStore
              .getState()
              .reviewAction(store.selectedId, { action: 'mark_unreadable' })
          }
          break
        case 'ArrowRight':
          e.preventDefault()
          store.selectRelative(1)
          break
        case 'ArrowLeft':
          e.preventDefault()
          store.selectRelative(-1)
          break
        case 'Escape':
          store.select(null)
          break
        default:
          break
      }
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === ' ') setSpacePressed(false)
    }
    const onBlur = () => setSpacePressed(false)
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', onBlur)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', onBlur)
    }
  }, [])

  return (
    <div className="workspace-page">
      <header className="app-header slim">
        <Link to="/" className="link-btn">
          ← Projects
        </Link>
        <h1>{project ? project.name : 'Loading…'}</h1>
        {image && (
          <span className="muted header-file">
            {image.filename} · {image.width}×{image.height}
          </span>
        )}
        <span className="header-spacer" />
        <span className="muted tiny">
          V select · R rect · P polygon · N/→ next · ← prev · U unreadable ·
          Enter save+next · Shift+Enter prev · Ctrl+Z/Y undo/redo · Ctrl+S save
        </span>
      </header>

      <div className="workspace-body">
        <DrawingListSidebar />

        <main className="canvas-area">
          <Toolbar
            stageRef={stageRef}
            hasSelection={!!ann.selectedId}
            onExport={handleExport}
          />
          <div className="stage-wrap">
            {image ? (
              <AnnotationStage
                ref={stageRef}
                image={image}
                annotations={ann.annotations}
                selectedId={ann.selectedId}
                tool={ann.tool}
                showLabels={ann.showLabels}
                showAnnotations={ann.showAnnotations}
                spacePressed={spacePressed}
                fitSignal={0}
                onSelect={ann.select}
                onCreate={handleCreate}
                onMoveStart={() => ann.pushHistory()}
                onBeginTransform={() => ann.pushHistory()}
                onUpdatePolygon={(id, polygon) => ann.updateAnnotation(id, { polygon })}
              />
            ) : (
              <div className="muted empty-hint center">
                Select a drawing from the left list to start annotating.
              </div>
            )}
          </div>
          <StatusBar />
        </main>

        <aside className="sidebar-right">
          <nav className="right-tabs">
            {(
              [
                ['inspect', 'Inspect'],
                ['auto', 'Auto OCR'],
                ['review', 'Review'],
              ] as const
            ).map(([tab, label]) => (
              <button
                key={tab}
                className={`tab ${rightTab === tab ? 'active' : ''}`}
                onClick={() => setRightTab(tab)}
              >
                {label}
              </button>
            ))}
          </nav>
          <div className="right-tab-content">
            {rightTab === 'inspect' && <AnnotationInspector />}
            {rightTab === 'auto' && <AutoAnnotatePanel />}
            {rightTab === 'review' && (
              <ReviewPanel
                onSelectAnnotation={(code) => {
                  useAnnotationStore.getState().select(code)
                  setRightTab('inspect')
                }}
              />
            )}
          </div>
        </aside>
      </div>
    </div>
  )
}