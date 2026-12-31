import { useOcrStore } from '../stores/ocrStore'
import { useWorkspaceStore } from '../stores/workspaceStore'
import type { ReviewSummary } from '../types'

interface Props {
  /** Jump to the Inspect tab with the annotation selected. */
  onSelectAnnotation?: (code: string) => void
}

function CountGrid({
  title,
  counts,
}: {
  title: string
  counts: Record<string, number>
}) {
  return (
    <div className="inspector-section">
      <label className="field-label">{title}</label>
      <div className="count-grid">
        {Object.entries(counts).map(([k, v]) => (
          <div key={k} className={`count-cell count-${v > 0 ? k : 'zero'}`}>
            <span className="count-value">{v}</span>
            <span className="count-key">{k}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function UnresolvedChips({
  title,
  codes,
  onSelectAnnotation,
}: {
  title: string
  codes: string[]
  onSelectAnnotation?: (code: string) => void
}) {
  if (codes.length === 0) return null
  return (
    <div className="inspector-section">
      <label className="field-label">
        {title} <span className="muted">({codes.length})</span>
      </label>
      <div className="chip-row unresolved-chips">
        {codes.map((code) => (
          <button
            key={code}
            className="chip chip-btn"
            title={`Select ${code}`}
            onClick={() => onSelectAnnotation?.(code)}
          >
            {code}
          </button>
        ))}
      </div>
    </div>
  )
}

export function ReviewPanel({ onSelectAnnotation }: Props) {
  const image = useWorkspaceStore((s) =>
    s.images.find((im) => im.id === s.selectedImageId) ?? null
  )
  const summary = useOcrStore((s) => s.summary)
  const summaryLoading = useOcrStore((s) => s.summaryLoading)
  const loadSummary = useOcrStore((s) => s.loadSummary)
  const busy = useOcrStore((s) => s.busy)
  const busyError = useOcrStore((s) => s.busyError)
  const completeReview = useOcrStore((s) => s.completeReview)

  if (!image) {
    return (
      <div className="inspector-body">
        <h2>Review</h2>
        <div className="muted empty-hint">Select a drawing to review.</div>
      </div>
    )
  }

  const s: ReviewSummary | null = summary?.image_id === image.id ? summary : null

  const stateBadge = s
    ? s.review_state === 'transcription_complete' ||
      s.review_state === 'geometry_complete'
      ? 'status-complete'
      : s.review_state === 'in_progress'
        ? 'status-in_progress'
        : ''
    : ''

  const confirmComplete = (geometry: boolean) => {
    if (!s) return
    const msg = geometry
      ? 'Mark GEOMETRY review complete?\n\nEvery proposed region must be accepted, rejected or ignored first.'
      : 'Mark TRANSCRIPTION review complete?\n\nEvery region must carry a reviewed (or marked unreadable) transcription first.'
    if (!window.confirm(msg)) return
    void completeReview(image.id, geometry, !geometry)
  }

  return (
    <div className="inspector-body">
      <h2>Review <span className="ann-code">{image.filename}</span></h2>

      {busyError && <div className="error-banner">{busyError}</div>}

      {!s && !summaryLoading && (
        <div className="muted empty-hint">
          No review summary yet.{' '}
          <button className="link-btn" onClick={() => void loadSummary(image.id)}>
            Load
          </button>
        </div>
      )}
      {summaryLoading && !s && <div className="muted tiny">Loading…</div>}

      {s && (
        <>
          <div className="inspector-row">
            <span className={`badge ${stateBadge}`}>{s.review_state}</span>
            <span className="muted tiny">
              {s.total_annotations} annotations · {s.ignored_count} ignored
            </span>
            <button
              className="link-btn"
              style={{ marginLeft: 'auto' }}
              onClick={() => void loadSummary(image.id)}
              title="Reload summary"
            >
              ⟳
            </button>
          </div>

          {s.pending_jobs.length > 0 && (
            <div className="inspector-section">
              <label className="field-label">Pending OCR jobs</label>
              {s.pending_jobs.map((j) => (
                <div key={j.id} className="chip-row">
                  <span className="badge status-in_progress">{j.status}</span>
                  <span className="muted tiny">{j.mode}</span>
                </div>
              ))}
            </div>
          )}

          <CountGrid title="Geometry" counts={s.geometry} />
          <CountGrid title="Transcription" counts={s.transcription} />
          <CountGrid title="Text presence" counts={s.text_presence} />

          <UnresolvedChips
            title="Geometry unresolved"
            codes={s.unresolved_geometry}
            onSelectAnnotation={onSelectAnnotation}
          />
          <UnresolvedChips
            title="Transcription unresolved"
            codes={s.unresolved_transcription}
            onSelectAnnotation={onSelectAnnotation}
          />

          <div className="inspector-section complete-row">
            <button
              className="btn"
              disabled={busy || s.geometry_complete}
              title={
                s.geometry_complete
                  ? 'Already marked complete'
                  : 'Confirm geometry review for this drawing'
              }
              onClick={() => confirmComplete(true)}
            >
              {s.geometry_complete ? '✓ Geometry complete' : 'Complete geometry'}
            </button>
            <button
              className="btn"
              disabled={
                busy || s.transcription_complete || !s.geometry_complete
              }
              title={
                s.transcription_complete
                  ? 'Already marked complete'
                  : !s.geometry_complete
                    ? 'Geometry completion is required first'
                    : 'Confirm transcription review for this drawing'
              }
              onClick={() => confirmComplete(false)}
            >
              {s.transcription_complete
                ? '✓ Transcription complete'
                : 'Complete transcription'}
            </button>
          </div>
        </>
      )}
    </div>
  )
}