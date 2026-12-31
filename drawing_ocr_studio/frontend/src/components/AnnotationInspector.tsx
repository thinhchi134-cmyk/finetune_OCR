import { useEffect, useMemo, useRef, useState } from 'react'
import { useAnnotationStore } from '../stores/annotationStore'
import { useOcrStore } from '../stores/ocrStore'
import { useWorkspaceStore } from '../stores/workspaceStore'
import { api } from '../services/api'
import { hypothesisText } from '../types'
import type { AnnoStatus, OcrHypothesis, TextPresence } from '../types'

const STATUSES: AnnoStatus[] = ['proposed', 'reviewed', 'ignored', 'rejected']
const PRESENCES: TextPresence[] = ['unknown', 'text', 'non_text', 'ambiguous']

// Curated special characters for engineering-drawing transcriptions
// (dimensions, arrows, geometry, Vietnamese). OOV marking is computed at
// runtime from the live dictionary — nothing is hardcoded here.
const CHAR_GROUPS: Array<{ label: string; chars: string[] }> = [
  {
    label: 'Dimensions',
    chars: ['⌀', 'Ø', 'ø', 'Φ', 'φ', '°', '±', '×', '÷', '²', '³', '½', '′', '″', '·'],
  },
  {
    label: 'Arrows & math',
    chars: ['→', '←', '↑', '↓', '—', '–', '…', '≈', '≠', '≤', '≥'],
  },
  { label: 'Geometry', chars: ['○', '□', '■', '△', '▲'] },
  {
    label: 'Vietnamese',
    chars: [
      'À', 'Â', 'Đ', 'Ấ', 'Ầ', 'Ằ', 'Ặ', 'Ế', 'Ỉ', 'Ị', 'Ọ', 'Ộ', 'Ớ', 'Ự',
      'ă', 'â', 'đ', 'ê', 'ô', 'ơ', 'ư',
    ],
  },
]

function codepointLabel(ch: string): string {
  const cp = (ch.codePointAt(0) ?? 0).toString(16).toUpperCase().padStart(4, '0')
  return `U+${cp}`
}

function confidenceLabel(h: OcrHypothesis): string | null {
  if (h.confidence === undefined || h.confidence === null) return null
  // Tesseract reports 0–100 word-confidence means; Paddle reports 0–1.
  const pct = h.engine.toLowerCase().includes('tesseract')
    ? h.confidence
    : h.confidence * 100
  return `${pct.toFixed(1)}%`
}

export function AnnotationInspector() {
  const annotations = useAnnotationStore((s) => s.annotations)
  const selectedId = useAnnotationStore((s) => s.selectedId)
  const updateAnnotation = useAnnotationStore((s) => s.updateAnnotation)
  const image = useWorkspaceStore((s) => {
    const id = s.selectedImageId
    return s.images.find((im) => im.id === id) ?? null
  })
  const busy = useOcrStore((s) => s.busy)
  const busyError = useOcrStore((s) => s.busyError)
  const caps = useOcrStore((s) => s.capabilities)
  const reviewAction = useOcrStore((s) => s.reviewAction)
  const recognizeOne = useOcrStore((s) => s.recognizeOne)
  const projectId = useWorkspaceStore((s) => s.project?.id ?? '')

  // Effective dictionary = pretrained ∪ proposed extension, so characters the
  // materialized VN extension already covers are not falsely flagged as OOV.
  const [dictChars, setDictChars] = useState<Set<string> | null>(null)
  useEffect(() => {
    let alive = true
    void Promise.all([api.getDictionary(), api.dictionaryCompatibility(projectId)])
      .then(([d, c]) => {
        if (!alive) return
        setDictChars(new Set([...(d.characters ?? []), ...(c.proposed_extension ?? [])]))
      })
      .catch(() => {
        /* dictionary unavailable → palette still works, OOV marking hidden */
      })
    return () => {
      alive = false
    }
  }, [projectId])

  const taRef = useRef<HTMLTextAreaElement>(null)

  const ann = annotations.find((a) => a.annotation_id === selectedId) ?? null

  // Cache-buster that changes exactly when the crop geometry/orientation changes.
  const cropRev = useMemo(() => {
    if (!ann) return 0
    const geo = ann.polygon.map((p) => p.map((n) => Math.round(n * 10)).join(',')).join(';')
    let h = 0
    for (let i = 0; i < geo.length; i++) h = (h * 31 + geo.charCodeAt(i)) | 0
    return h ^ ann.orientation
  }, [ann])

  // Characters of the CURRENT transcription missing from the effective
  // dictionary — REC training would treat them as out-of-vocabulary.
  const oovInText = useMemo(() => {
    if (!dictChars || !ann?.transcription) return [] as string[]
    const seen: string[] = []
    for (const ch of ann.transcription) {
      if (!dictChars.has(ch) && !seen.includes(ch)) seen.push(ch)
    }
    return seen
  }, [ann?.transcription, dictChars])

  if (!ann) {
    return (
      <div className="inspector-body">
        <h2>Annotation</h2>
        <div className="muted empty-hint">
          Select an annotation on the canvas, or draw one:
          <br />
          <br />
          <b>R</b> — rectangle (drag)
          <br />
          <b>P</b> — polygon (click vertices, Enter to close)
          <br />
          <b>V</b> — select / move / vertex edit
          <br />
          <br />
          Then type the transcription here. Nothing is auto-corrected: text is
          stored exactly as typed.
        </div>
      </div>
    )
  }

  // CRUD references use the internal id: ann_code is only unique within a
  // project, so two projects can hold the same code (crop/PUT/DELETE would
  // otherwise resolve to the wrong annotation).
  const serverRef = ann.id || ann.annotation_id
  const cropUrl = image
    ? `${api.cropUrl(image.id, serverRef)}&_=${cropRev}`
    : ''

  const geometryStatus = ann.geometry_status ?? 'proposed'
  const transcriptionStatus = ann.transcription_status ?? 'missing'
  const presence = ann.text_presence ?? 'unknown'
  const suggestion = (ann.suggested_transcription ?? '').trim()
  const showSuggestion =
    !!suggestion && transcriptionStatus !== 'reviewed'
  const isLocal = ann.annotation_id.startsWith('local-')
  const act = (payload: Parameters<typeof reviewAction>[1]) =>
    void reviewAction(serverRef, payload)

  // Insert a palette character at the caret (or append when unfocused),
  // then restore focus and caret position after the store re-render.
  const insertChar = (ch: string) => {
    const cur = ann.transcription ?? ''
    const ta = taRef.current
    const s = ta?.selectionStart ?? cur.length
    const e = ta?.selectionEnd ?? s
    updateAnnotation(ann.annotation_id, {
      transcription: cur.slice(0, s) + ch + cur.slice(e),
    })
    requestAnimationFrame(() => {
      ta?.focus()
      ta?.setSelectionRange(s + ch.length, s + ch.length)
    })
  }

  return (
    <div className="inspector-body">
      <h2>
        Annotation <span className="ann-code">{ann.annotation_id}</span>
      </h2>

      {busyError && <div className="error-banner">{busyError}</div>}

      {/* ---------------- geometry review ---------------- */}
      <div className="inspector-section">
        <div className="inspector-row">
          <span className="field-label">Geometry</span>
          <span className={`chip status-chip-${geometryStatus}`}>
            {geometryStatus}
          </span>
          <span style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
            <button
              className="btn tiny-btn"
              disabled={busy || geometryStatus === 'reviewed'}
              onClick={() => act({ action: 'accept_geometry' })}
              title="Confirm this region's shape (accept)"
            >
              Accept
            </button>
            <button
              className="btn tiny-btn"
              disabled={busy || geometryStatus === 'rejected'}
              onClick={() => act({ action: 'reject_geometry' })}
              title="Reject this proposal"
            >
              Reject
            </button>
          </span>
        </div>
        {geometryStatus === 'proposed' && (
          <div className="muted tiny">
            Proposed geometry — review the crop and accept or reject it.
          </div>
        )}
      </div>

      {/* ---------------- transcription ---------------- */}
      <div className="inspector-section">
        <label className="field-label" htmlFor="transcription">
          Transcription{' '}
          <span className={`chip status-chip-${transcriptionStatus}`}>
            {transcriptionStatus}
          </span>
        </label>
        <textarea
          id="transcription"
          ref={taRef}
          className="transcription-input"
          value={ann.transcription}
          rows={3}
          placeholder="Type text exactly as on the drawing (Unicode supported)…"
          onChange={(e) =>
            updateAnnotation(ann.annotation_id, { transcription: e.target.value })
          }
          spellCheck={false}
        />
        <div className="muted tiny">Stored verbatim — no automatic character replacement.</div>

        {oovInText.length > 0 && (
          <div className="oov-hint">
            ⚠ Not in dictionary (REC would be OOV):{' '}
            {oovInText
              .map((c) => `${c === '\n' ? '␊' : c} (${codepointLabel(c)})`)
              .join(', ')}
          </div>
        )}

        <div className="char-palette">
          {CHAR_GROUPS.map((g) => (
            <div className="char-palette-row" key={g.label}>
              <span className="char-palette-label">{g.label}</span>
              <span className="char-palette-keys">
                {g.chars.map((ch) => {
                  const oov = dictChars !== null && !dictChars.has(ch)
                  return (
                    <button
                      key={ch}
                      type="button"
                      className={`btn tiny-btn char-btn${oov ? ' char-btn-oov' : ''}`}
                      title={`${codepointLabel(ch)}${
                        oov
                          ? ' — not in dictionary (REC OOV)'
                          : dictChars
                            ? ' — in dictionary'
                            : ''
                      }`}
                      onClick={() => insertChar(ch)}
                    >
                      {ch}
                    </button>
                  )
                })}
              </span>
            </div>
          ))}
        </div>

        {showSuggestion && (
          <div className="suggestion-box">
            <div className="inspector-row">
              <span className="field-label">OCR suggestion</span>
              {ann.transcription && ann.transcription !== suggestion && (
                <span className="muted tiny">differs from current text</span>
              )}
            </div>
            <div className="hypo-text suggestion-text">{suggestion}</div>
            <div className="inspector-row" style={{ marginTop: 6 }}>
              <button
                className="btn tiny-btn primary"
                disabled={busy}
                onClick={() => act({ action: 'accept_transcription' })}
                title="Use the OCR suggestion as the reviewed transcription"
              >
                Accept suggestion
              </button>
              <button
                className="btn tiny-btn"
                disabled={busy}
                onClick={() => {
                  void navigator.clipboard?.writeText(suggestion)
                }}
              >
                Copy
              </button>
            </div>
          </div>
        )}

        <div className="inspector-row" style={{ marginTop: 8 }}>
          <button
            className="btn tiny-btn"
            disabled={busy || !ann.transcription.trim()}
            title="Save the typed text and mark the transcription reviewed"
            onClick={() =>
              act({ action: 'set_transcription', transcription: ann.transcription })
            }
          >
            Save &amp; mark reviewed
          </button>
          <button
            className="btn tiny-btn"
            disabled={busy || transcriptionStatus === 'unreadable'}
            title="Shortcut: U"
            onClick={() => act({ action: 'mark_unreadable' })}
          >
            Mark unreadable
          </button>
        </div>
        {transcriptionStatus === 'reviewed' && (
          <div className="muted tiny">
            Transcription confirmed by a human — re-running recognition will
            not overwrite it.
          </div>
        )}
      </div>

      {/* ---------------- text presence ---------------- */}
      <div className="inspector-section">
        <label className="field-label" htmlFor="presence">
          Text presence
        </label>
        <select
          id="presence"
          className="mini-select"
          value={presence}
          disabled={busy}
          onChange={(e) =>
            act({
              action: 'set_presence',
              text_presence: e.target.value as TextPresence,
            })
          }
        >
          {PRESENCES.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
      </div>

      {/* ---------------- re-recognize ---------------- */}
      <div className="inspector-section">
        <label className="field-label">Re-recognize this region</label>
        <div className="inspector-row">
          <button
            className="btn tiny-btn"
            disabled={busy || !caps?.modes?.det_paddle}
            title={
              caps?.modes?.det_paddle
                ? 'Run PP-OCRv5 recognition on the current polygon'
                : 'PP-OCRv5 mode unavailable'
            }
            onClick={() => void recognizeOne(serverRef, 'det_paddle')}
          >
            PP-OCRv5
          </button>
          <button
            className="btn tiny-btn"
            disabled={busy || !caps?.modes?.det_paddle_tesseract}
            title={
              caps?.modes?.det_paddle_tesseract
                ? 'Run PP-OCRv5 + Tesseract on the current polygon'
                : 'Tesseract mode unavailable'
            }
            onClick={() =>
              void recognizeOne(serverRef, 'det_paddle_tesseract')
            }
          >
            + Tesseract
          </button>
        </div>
      </div>

      {/* ---------------- legacy controls ---------------- */}
      <div className="inspector-section">
        <label className="field-label" htmlFor="status">
          Review status (legacy)
        </label>
        <select
          id="status"
          className="text-input"
          value={ann.status}
          onChange={(e) =>
            updateAnnotation(ann.annotation_id, {
              status: e.target.value as AnnoStatus,
            })
          }
        >
          {STATUSES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>

      <div className="inspector-row">
        <label className="field-label" htmlFor="orientation">
          Reading orientation
        </label>
        <select
          id="orientation"
          className="mini-select"
          value={ann.orientation}
          onChange={(e) =>
            updateAnnotation(ann.annotation_id, {
              orientation: Number(e.target.value),
            })
          }
        >
          <option value={0}>0°</option>
          <option value={90}>90°</option>
          <option value={180}>180°</option>
          <option value={270}>270°</option>
        </select>
      </div>

      <div className="inspector-row">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={ann.ignore}
            onChange={(e) =>
              updateAnnotation(ann.annotation_id, { ignore: e.target.checked })
            }
          />
          Ignore region (unreadable text)
        </label>
      </div>

      <div className="inspector-section">
        <div className="inspector-row">
          <span className="field-label">Source</span>
          <span className="chip">{ann.source}</span>
          <span className="field-label" style={{ marginLeft: 'auto' }}>
            Vertices
          </span>
          <span className="chip">{ann.polygon.length}</span>
        </div>
        {ann.provenance && Object.keys(ann.provenance).length > 0 && (
          <div className="provenance-box muted tiny">
            {Object.entries(ann.provenance).map(([k, v]) => (
              <div key={k}>
                {k}: {typeof v === 'object' ? JSON.stringify(v) : String(v)}
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="inspector-section">
        <label className="field-label">Rectified crop preview</label>
        <div className="crop-preview">
          {isLocal ? (
            <div className="muted tiny">Crop available after first save…</div>
          ) : (
            <img
              src={cropUrl}
              alt="rectified text crop"
              style={{
                transform: `rotate(${ann.orientation}deg)`,
                maxWidth: '100%',
                imageRendering: ann.orientation % 180 === 0 ? 'auto' : 'auto',
              }}
            />
          )}
        </div>
        <div className="muted tiny">
          Perspective-rectified at original resolution. Preview rotates with the
          chosen orientation.
        </div>
      </div>

      {ann.ocr_hypotheses.length > 0 && (
        <div className="inspector-section">
          <label className="field-label">
            OCR hypotheses{' '}
            <span className="muted">({ann.ocr_hypotheses.length})</span>
          </label>
          {ann.ocr_hypotheses.map((h, i) => {
            const text = hypothesisText(h)
            const conf = confidenceLabel(h)
            return (
              <div key={i} className="chip-row hypo-row">
                <span className="chip">{h.engine}</span>
                {h.status && <span className="chip">{h.status}</span>}
                <span
                  className="hypo-text hypo-copy"
                  title="Click to copy"
                  onClick={() => {
                    if (text) void navigator.clipboard?.writeText(text)
                  }}
                >
                  {text || <span className="muted">(empty)</span>}
                </span>
                {conf && <span className="muted tiny">{conf}</span>}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}