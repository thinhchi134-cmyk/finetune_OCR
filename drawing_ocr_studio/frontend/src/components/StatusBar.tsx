import { useAnnotationStore } from '../stores/annotationStore'
import { useUiStore } from '../stores/uiStore'
import { useWorkspaceStore } from '../stores/workspaceStore'

const SAVE_LABEL: Record<string, string> = {
  saved: '✓ Saved',
  dirty: '● Unsaved changes',
  saving: '… Saving',
  error: '✗ Save error',
}

export function StatusBar() {
  const cursor = useUiStore((s) => s.cursor)
  const zoom = useUiStore((s) => s.zoom)
  const image = useWorkspaceStore((s) => {
    const id = s.selectedImageId
    return s.images.find((im) => im.id === id) ?? null
  })
  const saveState = useAnnotationStore((s) => s.saveState)
  const saveError = useAnnotationStore((s) => s.saveError)
  const annotations = useAnnotationStore((s) => s.annotations)
  const selectedId = useAnnotationStore((s) => s.selectedId)
  const selIndex = annotations.findIndex((a) => a.annotation_id === selectedId)

  return (
    <footer className="status-bar">
      <span>
        {image ? `${image.width} × ${image.height} px` : 'No image'}
      </span>
      <span>Zoom: {(zoom * 100).toFixed(0)}%</span>
      <span>
        Cursor:{' '}
        {cursor ? `${cursor[0]}, ${cursor[1]}` : '—'}
      </span>
      <span>
        Annotations: {annotations.length}
        {selIndex >= 0 && ` · selected ${selIndex + 1}/${annotations.length}`}
      </span>
      <span
        className={`save-state save-${saveState}`}
        title={saveError ?? undefined}
      >
        {SAVE_LABEL[saveState] ?? saveState}
        {saveState === 'error' && saveError ? `: ${saveError}` : ''}
      </span>
    </footer>
  )
}