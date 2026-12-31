import { useEffect, useMemo, useState } from 'react'
import { api } from '../services/api'
import { useOcrStore } from '../stores/ocrStore'
import { useWorkspaceStore } from '../stores/workspaceStore'
import { isJobActive } from '../types'
import type { EvalModelOption, OcrClearResult, OcrMode } from '../types'

const MODES: { value: OcrMode; label: string; desc: string }[] = [
  {
    value: 'det_only',
    label: 'Detection only (PaddleX)',
    desc: 'Text-box proposals without recognition. Works standalone — no rec model needed.',
  },
  {
    value: 'det_paddle',
    label: 'Detection + PP-OCRv5',
    desc: 'Adds PP-OCRv5_server_rec suggestions for each proposed box.',
  },
  {
    value: 'det_paddle_tesseract',
    label: 'Detection + PP-OCRv5 + Tesseract',
    desc: 'Adds Tesseract hypotheses alongside PP-OCRv5 for comparison.',
  },
]

type ResolutionMode = 'fixed' | 'native' | 'roi'

function parseRois(text: string): { name?: string; bbox: [number, number, number, number] }[] {
  const out: { name?: string; bbox: [number, number, number, number] }[] = []
  for (const line of text.split('\n')) {
    const t = line.trim()
    if (!t || t.startsWith('#')) continue
    const parts = t.split(/[,\s]+/).map(Number)
    if (parts.length === 4 && parts.every((n) => Number.isFinite(n))) {
      out.push({ bbox: [parts[0], parts[1], parts[2], parts[3]] })
    }
  }
  return out
}

export function AutoAnnotatePanel() {
  const image = useWorkspaceStore((s) =>
    s.images.find((im) => im.id === s.selectedImageId) ?? null
  )
  const caps = useOcrStore((s) => s.capabilities)
  const capsLoading = useOcrStore((s) => s.capsLoading)
  const capsError = useOcrStore((s) => s.capsError)
  const loadCapabilities = useOcrStore((s) => s.loadCapabilities)
  const job = useOcrStore((s) => s.job)
  const jobImageId = useOcrStore((s) => s.jobImageId)
  const jobError = useOcrStore((s) => s.jobError)
  const startJob = useOcrStore((s) => s.startJob)
  const cancelJob = useOcrStore((s) => s.cancelJob)
  const busy = useOcrStore((s) => s.busy)
  const busyError = useOcrStore((s) => s.busyError)
  const clearOcrResults = useOcrStore((s) => s.clearOcrResults)

  const [mode, setMode] = useState<OcrMode>('det_paddle')
  const [resolution, setResolution] = useState<ResolutionMode>('fixed')
  const [limitSideLen, setLimitSideLen] = useState('')
  const [roiText, setRoiText] = useState('')
  const [detModel, setDetModel] = useState('')
  const [ftModels, setFtModels] = useState<EvalModelOption[]>([])
  const [includeReviewed, setIncludeReviewed] = useState(false)
  const [clearCounts, setClearCounts] = useState<OcrClearResult | null>(null)
  const [clearResult, setClearResult] = useState<OcrClearResult | null>(null)

  // Phase 06G: per-job detection models — Phase 05D inference exports from
  // the model registry. Checkpoint-only entries (needs_prepare_export) cannot
  // run inference and are filtered out; empty selection = configured official.
  useEffect(() => {
    let alive = true
    api
      .evaluationModels()
      .then((ms) => {
        if (alive) {
          setFtModels(
            ms.filter((m) => m.model_type === 'det' && !m.needs_prepare_export)
          )
        }
      })
      .catch(() => {
        if (alive) setFtModels([])
      })
    return () => {
      alive = false
    }
  }, [])

  useEffect(() => {
    void loadCapabilities()
  }, [loadCapabilities])

  useEffect(() => {
    if (!caps) return
    const cfgMode = caps.resolution?.mode
    if (cfgMode === 'native' || cfgMode === 'roi' || cfgMode === 'fixed') {
      setResolution(cfgMode)
    }
    if (caps.resolution?.limit_side_len) {
      setLimitSideLen(String(caps.resolution.limit_side_len))
    }
  }, [caps])

  const rois = useMemo(() => parseRois(roiText), [roiText])

  const active = isJobActive(job) && jobImageId === image?.id
  const finished =
    job && jobImageId === image?.id && !isJobActive(job) ? job : null

  // Dry-run counts for the clear section; refreshed when the image, the
  // finished job, the include-reviewed toggle or a clear result changes.
  useEffect(() => {
    if (!image) {
      setClearCounts(null)
      return
    }
    let alive = true
    api
      .clearOcrAnnotations(image.id, { dryRun: true, includeReviewed })
      .then((r) => {
        if (alive) setClearCounts(r)
      })
      .catch(() => {
        if (alive) setClearCounts(null)
      })
    return () => {
      alive = false
    }
  }, [image?.id, finished?.id, finished?.status, clearResult, includeReviewed])

  const modeAvailable = caps ? !!caps.modes?.[mode] : false
  const selectedDetModel =
    ftModels.find((m) => m.model_id === detModel) ?? null
  const limitNum = Number(limitSideLen)
  const limitValid =
    resolution !== 'fixed' ||
    (limitSideLen.trim() !== '' &&
      Number.isFinite(limitNum) &&
      limitNum > 0 &&
      limitNum <= 16384)
  const roiValid = resolution !== 'roi' || rois.length > 0
  const canStart =
    !!image &&
    !active &&
    !!caps &&
    caps.ready &&
    modeAvailable &&
    limitValid &&
    roiValid

  const start = () => {
    if (!image || !canStart) return
    void startJob(image.id, {
      mode,
      resolution_mode: resolution,
      limit_side_len:
        resolution === 'fixed' && limitValid ? Math.round(limitNum) : null,
      rois: resolution === 'roi' ? rois : null,
      det_model: detModel || null,
    })
  }

  const clear = () => {
    if (!image) return
    const msg = includeReviewed
      ? 'Delete ALL Auto-OCR boxes on this image, including reviewed/rejected ones? Your review work on them is lost. Hand-drawn annotations are never deleted.'
      : 'Delete the unreviewed Auto-OCR boxes on this image? Reviewed/rejected rows and hand-drawn annotations are kept.'
    if (!window.confirm(msg)) return
    setClearResult(null)
    void clearOcrResults(image.id, includeReviewed).then((r) => {
      if (r) setClearResult(r)
    })
  }

  return (
    <div className="inspector-body">
      <h2>
        Auto-annotate{' '}
        {image ? <span className="ann-code">{image.filename}</span> : null}
      </h2>

      {!image && (
        <div className="muted empty-hint">
          Select a drawing from the left list to run OCR on it.
        </div>
      )}

      {capsError && (
        <div className="error-banner">Capabilities failed: {capsError}</div>
      )}

      {capsLoading && !caps && (
        <div className="muted tiny">Checking OCR engines…</div>
      )}

      {caps && !caps.ready && (
        <div className="warn-list">
          {caps.warnings.map((w, i) => (
            <div key={i} className="warn-item">
              ⚠ {w}
            </div>
          ))}
          <div className="muted tiny">
            Models are never downloaded automatically — place them in the
            configured model root first.
          </div>
        </div>
      )}

      {image && (
        <>
          <div className="inspector-section">
            <label className="field-label">Engine mode</label>
            {MODES.map((m) => {
              const available = caps ? !!caps.modes?.[m.value] : false
              return (
                <label
                  key={m.value}
                  className={`mode-option ${available ? '' : 'disabled'}`}
                >
                  <input
                    type="radio"
                    name="ocr-mode"
                    value={m.value}
                    checked={mode === m.value}
                    disabled={!available}
                    onChange={() => setMode(m.value)}
                  />
                  <span>
                    <b>{m.label}</b>
                    {!available && (
                      <span className="muted tiny"> — unavailable</span>
                    )}
                    <div className="muted tiny mode-desc">{m.desc}</div>
                  </span>
                </label>
              )
            })}
          </div>

          <div className="inspector-section">
            <label className="field-label" htmlFor="ocr-det-model">
              Detection model
            </label>
            <select
              id="ocr-det-model"
              className="mini-select"
              value={detModel}
              onChange={(e) => setDetModel(e.target.value)}
            >
              <option value="">
                Official ({caps?.det_model ?? 'PP-OCRv5_server_det'}) — config
                default
              </option>
              {ftModels.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.training_run_id || m.model_id}
                  {m.test_only ? ' · TEST-ONLY' : ''}
                </option>
              ))}
            </select>
            {selectedDetModel?.test_only && (
              <div style={{ marginTop: 6 }}>
                <span
                  className="chip"
                  title="TEST-ONLY: synthetic smoke model, never a production candidate"
                >
                  TEST-ONLY
                </span>{' '}
                <span className="muted tiny">
                  Validates the pipeline; detection quality on real drawings
                  is meaningless.
                </span>
              </div>
            )}
            {ftModels.length === 0 && (
              <div className="muted tiny" style={{ marginTop: 6 }}>
                No fine-tuned model exports found — Phase 05D exports appear
                here automatically.
              </div>
            )}
          </div>

          <div className="inspector-section">
            <label className="field-label">
              Auto-OCR results on this image
            </label>
            {clearCounts === null ? (
              <div className="muted tiny">Checking existing proposals…</div>
            ) : clearCounts.will_delete + clearCounts.kept_ocr_reviewed ===
                0 &&
              clearCounts.kept_human === 0 ? (
              <div className="muted tiny">
                No annotations on this image yet.
              </div>
            ) : (
              <div className="muted tiny" style={{ marginBottom: 6 }}>
                {clearCounts.will_delete} Auto-OCR box
                {clearCounts.will_delete === 1 ? '' : 'es'} will be deleted
                {clearCounts.kept_ocr_reviewed > 0 && (
                  <>
                    {' '}
                    · {clearCounts.kept_ocr_reviewed} kept (reviewed /
                    rejected / ignored or hand-typed)
                  </>
                )}
                {clearCounts.kept_human > 0 && (
                  <>
                    {' '}
                    · {clearCounts.kept_human} hand-drawn annotation
                    {clearCounts.kept_human === 1 ? '' : 's'} never touched
                  </>
                )}
              </div>
            )}
            <label className="mode-option tiny">
              <input
                type="checkbox"
                checked={includeReviewed}
                onChange={(e) => setIncludeReviewed(e.target.checked)}
              />
              <span>
                <b>Include reviewed / rejected rows</b>
                <div className="muted tiny">
                  Also deletes OCR proposals you have acted on — the review
                  work on them is lost. Hand-drawn annotations are never
                  deleted.
                </div>
              </span>
            </label>
            <button
              className="btn danger"
              disabled={
                active || busy || clearCounts === null ||
                clearCounts.will_delete === 0
              }
              title={
                active
                  ? 'A job is running — cancel it first'
                  : clearCounts !== null && clearCounts.will_delete === 0
                    ? 'Nothing to delete with the current selection'
                    : undefined
              }
              onClick={clear}
            >
              Clear Auto-OCR results
            </button>
            {clearResult && (
              <div className="muted tiny" style={{ marginTop: 6 }}>
                Deleted {clearResult.deleted} box
                {clearResult.deleted === 1 ? '' : 'es'} · kept{' '}
                {clearResult.kept_ocr_reviewed} protected OCR · kept{' '}
                {clearResult.kept_human} hand-drawn. Pick another detection
                model above and press Start to re-run.
              </div>
            )}
            {busyError && (
              <div className="error-banner">Clear failed: {busyError}</div>
            )}
          </div>

          <div className="inspector-section">
            <label className="field-label" htmlFor="ocr-resolution">
              Resolution policy
            </label>
            <select
              id="ocr-resolution"
              className="mini-select"
              value={resolution}
              onChange={(e) => setResolution(e.target.value as ResolutionMode)}
            >
              <option value="fixed">
                Fixed max side{caps ? ` (${caps.resolution?.limit_side_len ?? 1920})` : ''}
              </option>
              <option value="native">Native resolution</option>
              <option value="roi">ROI only</option>
            </select>

            {resolution === 'fixed' && (
              <div className="inspector-row" style={{ marginTop: 8 }}>
                <label className="field-label" htmlFor="ocr-limit">
                  Max side (px)
                </label>
                <input
                  id="ocr-limit"
                  className="text-input"
                  style={{ width: 100 }}
                  value={limitSideLen}
                  onChange={(e) => setLimitSideLen(e.target.value)}
                  inputMode="numeric"
                />
              </div>
            )}

            {resolution === 'roi' && (
              <div style={{ marginTop: 8 }}>
                <label className="field-label" htmlFor="ocr-rois">
                  Regions of interest — one per line: x0,y0,x1,y1 (pixels)
                </label>
                <textarea
                  id="ocr-rois"
                  className="transcription-input roi-input"
                  rows={3}
                  value={roiText}
                  placeholder={'100,200,900,600\n# comments allowed'}
                  onChange={(e) => setRoiText(e.target.value)}
                  spellCheck={false}
                />
                {rois.length === 0 && (
                  <div className="muted tiny">
                    ROI mode requires at least one valid bbox.
                  </div>
                )}
              </div>
            )}
          </div>

          {!active && (
            <div className="inspector-section">
              <button
                className="btn primary"
                disabled={!canStart}
                onClick={start}
                title={
                  !caps?.ready
                    ? 'OCR engines not ready — see warnings'
                    : !modeAvailable
                      ? 'Selected mode unavailable'
                      : !limitValid
                        ? 'Invalid max side'
                        : !roiValid
                          ? 'ROI mode needs at least one bbox'
                          : undefined
                }
              >
                Start auto-annotation
              </button>
              <div className="muted tiny" style={{ marginTop: 6 }}>
                Proposals never overwrite reviewed annotations. Duplicates and
                reviewed regions are skipped automatically.
              </div>
            </div>
          )}

          {active && job && (
            <div className="inspector-section job-progress">
              <div className="inspector-row">
                <span className={`badge status-in_progress`}>{job.status}</span>
                <span className="muted tiny">{job.mode}</span>
              </div>
              <div className="progress-row">
                <span>detections</span>
                <b>{job.detections_count}</b>
              </div>
              <div className="progress-row">
                <span>proposed</span>
                <b>{job.proposed_count}</b>
              </div>
              <div className="progress-row">
                <span>duplicates skipped</span>
                <b>{job.duplicates_skipped}</b>
              </div>
              <div className="progress-row">
                <span>reviewed untouched</span>
                <b>{job.reviewed_untouched}</b>
              </div>
              {job.cancel_requested && (
                <div className="muted tiny">Cancellation requested…</div>
              )}
              <button className="btn danger" onClick={() => void cancelJob()}>
                Cancel job
              </button>
            </div>
          )}

          {jobError && (
            <div className="error-banner">OCR job error: {jobError}</div>
          )}

          {finished && (
            <div className="inspector-section">
              <label className="field-label">Last job</label>
              <div className="inspector-row">
                <span
                  className={`badge ${
                    finished.status === 'completed'
                      ? 'status-complete'
                      : 'status-in_progress'
                  }`}
                >
                  {finished.status}
                </span>
                <span className="muted tiny">{finished.mode}</span>
              </div>
              {finished.status === 'completed' && (
                <div className="muted tiny">
                  {finished.detections_count} detections →{' '}
                  {finished.proposed_count} new proposals (
                  {finished.duplicates_skipped} duplicates skipped,{' '}
                  {finished.reviewed_untouched} reviewed untouched) on{' '}
                  {finished.device || '—'}.
                </div>
              )}
              {finished.status === 'failed' && finished.error && (
                <div className="error-banner">{finished.error}</div>
              )}
              {finished.status === 'cancelled' && (
                <div className="muted tiny">Job cancelled.</div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  )
}