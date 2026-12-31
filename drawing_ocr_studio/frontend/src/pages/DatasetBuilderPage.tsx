import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../services/api'
import { useDatasetStore } from '../stores/datasetStore'
import { useProjectStore } from '../stores/projectStore'
import type { DatasetSummary, ExtendedDictionary, PolygonRepairResult, SplitPlan, ValidationResult } from '../types'
import { isDatasetJobActive } from '../types'

type Strategy = 'manual' | 'drawing_group' | 'project_group'

function IssueList({ title, issues }: { title: string; issues: unknown[] }) {
  if (!issues.length) return null
  return (
    <div className="issue-group">
      <h4>{title} ({issues.length})</h4>
      <ul className="issue-list">
        {issues.slice(0, 30).map((raw, i) => {
          const it = raw as Record<string, unknown>
          return (
            <li key={i}>
              <code>{String(it.reason ?? it.code ?? '')}</code>
              {it.filename ? <span className="muted"> · {String(it.filename)}</span> : null}
              {it.explanation ? <div className="tiny muted">{String(it.explanation)}</div> : null}
            </li>
          )
        })}
        {issues.length > 30 && <li className="muted">… {issues.length - 30} more</li>}
      </ul>
    </div>
  )
}

export function DatasetBuilderPage() {
  const navigate = useNavigate()
  const { projects, load: loadProjects } = useProjectStore()
  const {
    datasets, loading: datasetsLoading, error,
    job, jobBusy, exportDataset, cancelJob, loadDatasets, reset,
    compatibility, loadCompatibility,
  } = useDatasetStore()

  // recognition dictionary state (Phase 06G+: extended VN dictionary)
  const [extendedDict, setExtendedDict] = useState<ExtendedDictionary | null>(null)
  const [dictBusy, setDictBusy] = useState('')
  const [dictError, setDictError] = useState<string | null>(null)
  const dictionaryPath = extendedDict?.path ?? ''

  // batch text-presence confirmation (REC eligibility unblock)
  const [presenceBusy, setPresenceBusy] = useState('')
  const [presenceMsg, setPresenceMsg] = useState('')

  // polygon auto-repair (export-blocking geometry errors)
  const [repairBusy, setRepairBusy] = useState('')
  const [repairReport, setRepairReport] = useState<PolygonRepairResult | null>(null)
  const [repairMsg, setRepairMsg] = useState('')

  // form state
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [categories, setCategories] = useState('')
  const [types, setTypes] = useState<Set<'det' | 'rec'>>(new Set(['det', 'rec']))
  const [strategy, setStrategy] = useState<Strategy>('drawing_group')
  const [ratios, setRatios] = useState({ train: 0.7, val: 0.15, test: 0.15 })
  const [seed, setSeed] = useState(42)
  const [datasetName, setDatasetName] = useState('')
  const [version, setVersion] = useState('v1')

  // readiness summaries
  const [summaries, setSummaries] = useState<Record<string, DatasetSummary>>({})

  // validation / split results
  const [validation, setValidation] = useState<ValidationResult | null>(null)
  const [splitPlan, setSplitPlan] = useState<SplitPlan | null>(null)
  const [busyAction, setBusyAction] = useState('')

  // history selection
  const [selectedVersion, setSelectedVersion] = useState<{ datasetId: string; version: string } | null>(null)
  const [statistics, setStatistics] = useState<Record<string, unknown> | null>(null)
  const [exportReport, setExportReport] = useState<Record<string, unknown> | null>(null)
  const [manifest, setManifest] = useState<Record<string, unknown> | null>(null)

  useEffect(() => {
    void loadProjects()
    void loadDatasets()
    return () => reset()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const cfg = useMemo(() => ({
    project_ids: [...selected],
    categories: categories.split(',').map((s) => s.trim()).filter(Boolean),
    types: [...types],
    split_strategy: strategy,
    ratios,
    seed,
    dictionary: dictionaryPath ? { mode: 'imported' as const, path: dictionaryPath } : undefined,
  }), [selected, categories, types, strategy, ratios, seed, dictionaryPath])

  // refresh readiness summaries when selection or active dictionary changes
  useEffect(() => {
    let alive = true
    void (async () => {
      const next: Record<string, DatasetSummary> = {}
      for (const pid of selected) {
        try {
          next[pid] = await api.datasetSummary(pid, dictionaryPath)
        } catch { /* surfaced via error banner on export */ }
      }
      if (alive) setSummaries(next)
    })()
    return () => { alive = false }
  }, [selected, dictionaryPath])

  // dictionary compatibility for the first selected project (display only;
  // materialize covers the union of all selected projects)
  useEffect(() => {
    void loadCompatibility(selected.size ? [...selected][0] : '')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected])

  const onMaterializeDict = async () => {
    setDictBusy('materialize')
    setDictError(null)
    try {
      setExtendedDict(await api.materializeDictionary([...selected]))
    } catch (e) {
      setDictError((e as Error).message)
    } finally {
      setDictBusy('')
    }
  }

  const onConfirmPresence = async (pid: string, count: number) => {
    if (!window.confirm(
      `Confirm text presence for ${count} reviewed annotation(s)?\n` +
      'They will be marked as containing text (required for REC eligibility). ' +
      'Explicit presence choices are never overwritten.'
    )) return
    setPresenceBusy(pid)
    setPresenceMsg('')
    try {
      const res = await api.confirmPresence(pid)
      setPresenceMsg(
        `Confirmed ${res.updated} annotation(s)` +
        (Object.keys(res.skipped).length
          ? `; skipped ${Object.entries(res.skipped).map(([k, v]) => `${k}:${v}`).join(', ')}`
          : '')
      )
      try {
        const s = await api.datasetSummary(pid, dictionaryPath)
        setSummaries((prev) => ({ ...prev, [pid]: s }))
      } catch { /* keep previous summary */ }
    } catch (e) {
      setPresenceMsg(`Confirm failed: ${(e as Error).message}`)
    } finally {
      setPresenceBusy('')
    }
  }

  const onRepairPolygons = async (pid: string, count: number) => {
    if (!window.confirm(
      `Repair ${count} bad polygon(s)?\n` +
      'Only self-intersecting / out-of-bounds polygons are refit within their ' +
      'original extent (hull reorder or clamp to image bounds). Statuses and ' +
      'review flags are untouched; a before/after report is shown below.'
    )) return
    setRepairBusy(pid)
    setRepairReport(null)
    setRepairMsg('')
    try {
      const res = await api.repairPolygons(pid)
      setRepairReport(res)
      try {
        const s = await api.datasetSummary(pid, dictionaryPath)
        setSummaries((prev) => ({ ...prev, [pid]: s }))
      } catch { /* keep previous summary */ }
    } catch (e) {
      setRepairMsg(`Repair failed: ${(e as Error).message}`)
    } finally {
      setRepairBusy('')
    }
  }

  const toggleProject = (pid: string) => {
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(pid)) next.delete(pid)
      else next.add(pid)
      return next
    })
  }

  const onValidate = async () => {
    setBusyAction('validate')
    try {
      setValidation(await api.validateDataset(cfg))
      setSplitPlan(null)
    } finally {
      setBusyAction('')
    }
  }

  const onPreviewSplit = async () => {
    setBusyAction('split')
    try {
      const plan = await api.previewSplit(cfg)
      setSplitPlan(plan)
    } finally {
      setBusyAction('')
    }
  }

  const onExport = async () => {
    if (!datasetName.trim() || !version.trim() || selected.size === 0) return
    setValidation(null)
    setSplitPlan(null)
    setSelectedVersion(null)
    setStatistics(null)
    setExportReport(null)
    await exportDataset({ ...cfg, dataset_name: datasetName.trim(), version: version.trim() })
  }

  const openVersion = async (datasetId: string, ver: string) => {
    setSelectedVersion({ datasetId, version: ver })
    setManifest(null)
    try {
      const [stats, report] = await Promise.all([
        api.versionStatistics(datasetId, ver),
        api.versionExportReport(datasetId, ver),
      ])
      setStatistics(stats)
      setExportReport(report)
    } catch {
      setStatistics(null)
      setExportReport(null)
    }
    // manifest.json carries the preview file list for older export reports
    try {
      const res = await fetch(api.datasetFileUrl(datasetId, ver, 'manifest.json'))
      if (res.ok) setManifest(await res.json())
    } catch {
      /* previews optional */
    }
  }

  const reportCounts = (exportReport?.counts ?? manifest?.counts) as
    | Record<string, unknown>
    | undefined
  const previewFiles = (reportCounts?.previews as Record<string, unknown> | undefined)
    ?.files as
    | { detection?: string[]; recognition?: string[]; exclusions?: string[] }
    | undefined

  const jobActive = isDatasetJobActive(job)
  const canExport = selected.size > 0 && datasetName.trim() !== '' && version.trim() !== '' && !jobBusy && !jobActive

  return (
    <div className="dataset-page">
      <header className="app-header slim">
        <h1>Dataset Builder</h1>
        <span className="muted">Phase 04 · validate → split → export PaddleOCR datasets</span>
        <div className="header-spacer" />
        <button className="btn" onClick={() => navigate('/')}>← Projects</button>{' '}
        <button className="btn" onClick={() => navigate('/training')}>→ Training</button>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <div className="dataset-columns">
        {/* ------------------------------------------------ source */}
        <section className="panel">
          <h2>1 · Source data</h2>
          <div className="project-check-list">
            {projects.filter((p) => !p.archived).map((p) => (
              <label key={p.id} className="checkbox-label">
                <input
                  type="checkbox"
                  checked={selected.has(p.id)}
                  onChange={() => toggleProject(p.id)}
                />
                {p.name}
                <span className="muted tiny"> · {p.image_count} drawings</span>
              </label>
            ))}
            {!projects.length && !datasetsLoading && (
              <div className="muted empty-hint">No projects yet.</div>
            )}
          </div>

          <div className="create-row">
            <input
              className="text-input"
              placeholder="Category filter (comma-separated, empty = all)"
              value={categories}
              onChange={(e) => setCategories(e.target.value)}
            />
          </div>

          <div className="filter-row">
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={types.has('det')}
                onChange={() => setTypes((prev) => {
                  const next = new Set(prev)
                  if (next.has('det')) next.delete('det'); else next.add('det')
                  return next
                })}
              />
              Detection (DET)
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={types.has('rec')}
                onChange={() => setTypes((prev) => {
                  const next = new Set(prev)
                  if (next.has('rec')) next.delete('rec'); else next.add('rec')
                  return next
                })}
              />
              Recognition (REC)
            </label>
          </div>

          {Object.entries(summaries).map(([pid, s]) => (
            <div key={pid} className="summary-card">
              <div className="summary-title">
                {projects.find((p) => p.id === pid)?.name ?? pid}
                <span className={`chip ${s.validation_status === 'ok' ? 'chip-ok' : 'chip-warn'}`}>
                  {s.validation_status}
                </span>
              </div>
              <table className="kv-table">
                <tbody>
                  <tr><td>Drawings</td><td>{s.total_drawings} (geometry complete: {s.geometry_complete_drawings})</td></tr>
                  <tr><td>Reviewed geometry / transcription</td><td>{s.reviewed_geometry_count} / {s.reviewed_transcription_count}</td></tr>
                  <tr><td>Proposed / rejected / ignored</td><td>{s.proposed_annotation_count} / {s.rejected_annotation_count} / {s.ignored_annotation_count}</td></tr>
                  <tr><td>Eligible DET images</td><td>{s.eligible_detection_images}</td></tr>
                  <tr><td>Eligible REC samples</td><td>{s.eligible_recognition_samples}</td></tr>
                  <tr><td>Dictionary</td><td>{s.dictionary.source} · {s.dictionary.size} chars</td></tr>
                </tbody>
              </table>
              {s.presence_unconfirmed_count > 0 && (
                <div className="create-row">
                  <button
                    className="btn"
                    onClick={() => void onConfirmPresence(pid, s.presence_unconfirmed_count)}
                    disabled={presenceBusy !== ''}
                  >
                    {presenceBusy === pid
                      ? 'Confirming…'
                      : `Confirm text presence (${s.presence_unconfirmed_count})`}
                  </button>
                  <span className="tiny muted">
                    Reviewed annotations need presence = text for REC eligibility.
                  </span>
                </div>
              )}
              {s.bad_polygon_count > 0 && (
                <div className="create-row">
                  <button
                    className="btn"
                    onClick={() => void onRepairPolygons(pid, s.bad_polygon_count)}
                    disabled={repairBusy !== ''}
                  >
                    {repairBusy === pid
                      ? 'Repairing…'
                      : `Repair bad polygons (${s.bad_polygon_count})`}
                  </button>
                  <span className="tiny muted">
                    Self-intersecting / out-of-bounds polygons block their whole
                    image from export; the refit stays within the original extent.
                  </span>
                </div>
              )}
              {s.blocking_errors.length > 0 && (
                <div className="tiny muted">
                  {s.blocking_errors.length} blocking issue(s) — run Validate for details.
                </div>
              )}
            </div>
          ))}
          {presenceMsg && <div className="tiny muted">{presenceMsg}</div>}
          {repairMsg && <div className="tiny muted">{repairMsg}</div>}
          {repairReport && (
            <div className="tiny">
              <div>
                Polygon repair: <strong>{repairReport.repaired}</strong> repaired,{' '}
                <strong>{repairReport.unrepairable}</strong> unrepairable
                {Object.keys(repairReport.by_reason).length
                  ? ` (${Object.entries(repairReport.by_reason)
                      .map(([k, v]) => `${k}:${v}`).join(', ')})`
                  : ''}
                {' '}of {repairReport.checked} annotation(s) checked.
                {repairReport.other_geometry_errors_untouched
                  && Object.keys(repairReport.other_geometry_errors_untouched).length > 0
                  ? ` Untouched other errors: ${Object.entries(
                      repairReport.other_geometry_errors_untouched)
                      .map(([k, v]) => `${k}:${v}`).join(', ')}.`
                  : ''}
              </div>
              {(repairReport.repaired_items.length > 0
                || repairReport.unrepairable_items.length > 0) && (
                <details>
                  <summary>before / after</summary>
                  <table className="kv-table">
                    <tbody>
                      {repairReport.repaired_items.map((it) => (
                        <tr key={it.internal_id}>
                          <td>{it.annotation_id}</td>
                          <td>{it.reasons.join(', ')} → {it.strategy}</td>
                          <td className="tiny muted">
                            {JSON.stringify(it.old_polygon)} → {JSON.stringify(it.new_polygon)}
                          </td>
                        </tr>
                      ))}
                      {repairReport.unrepairable_items.map((it) => (
                        <tr key={it.internal_id}>
                          <td>{it.annotation_id}</td>
                          <td>{it.reasons.join(', ')}</td>
                          <td className="tiny muted">{it.note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </details>
              )}
            </div>
          )}
        </section>

        {/* ------------------------------------------------ split */}
        <section className="panel">
          <h2>2 · Split &amp; validation</h2>
          <div className="create-row">
            <select
              className="mini-select"
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as Strategy)}
            >
              <option value="manual">Manual (image split field)</option>
              <option value="drawing_group">By drawing (group)</option>
              <option value="project_group">By project (group)</option>
            </select>
            <input
              className="text-input num"
              type="number" step="0.05" min="0" max="1"
              value={ratios.train}
              onChange={(e) => setRatios({ ...ratios, train: Number(e.target.value) })}
              title="train ratio"
            />
            <input
              className="text-input num"
              type="number" step="0.05" min="0" max="1"
              value={ratios.val}
              onChange={(e) => setRatios({ ...ratios, val: Number(e.target.value) })}
              title="val ratio"
            />
            <input
              className="text-input num"
              type="number" step="0.05" min="0" max="1"
              value={ratios.test}
              onChange={(e) => setRatios({ ...ratios, test: Number(e.target.value) })}
              title="test ratio"
            />
            <input
              className="text-input num"
              type="number" min="0"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
              title="seed"
            />
          </div>

          <div className="result-block">
            <h3>Character dictionary</h3>
            {!compatibility && <div className="muted tiny">Loading dictionary compatibility…</div>}
            {compatibility && compatibility.unsupported_char_count > 0 && (
              <>
                <div className="tiny muted">
                  {compatibility.unsupported_char_count} unsupported character
                  occurrence(s) ({Object.keys(compatibility.unsupported_characters).length}{' '}
                  distinct) against the pretrained dictionary ({compatibility.pretrained_size}{' '}
                  chars). Affected annotations stay excluded from REC export until a
                  recognition model trained on the extended dictionary exists.
                </div>
                <div className="tiny">
                  Missing:{' '}
                  <code>
                    {Object.keys(compatibility.unsupported_characters)
                      .filter((ch) => !(ch in (compatibility.unrepresentable_characters ?? {})))
                      .join(' ')}
                  </code>
                </div>
                {compatibility.unrepresentable_characters &&
                  Object.keys(compatibility.unrepresentable_characters).length > 0 && (
                  <div className="tiny err-text">
                    {Object.keys(compatibility.unrepresentable_characters).length} control
                    character(s) ({Object.values(compatibility.unrepresentable_characters)
                      .map((c) => c.codepoint).join(', ')}) cannot be stored in a
                    line-based dictionary — clean those transcriptions; validation will
                    keep flagging them until then.
                  </div>
                )}
                {!extendedDict && (
                  <div className="create-row">
                    <button
                      className="btn"
                      onClick={() => void onMaterializeDict()}
                      disabled={dictBusy !== '' || selected.size === 0}
                    >
                      {dictBusy === 'materialize'
                        ? 'Materializing…'
                        : `Materialize extended dictionary (+${compatibility.proposed_extension.length - compatibility.pretrained_size} chars)`}
                    </button>
                  </div>
                )}
                {dictError && <div className="tiny err-text">{dictError}</div>}
              </>
            )}
            {compatibility && compatibility.unsupported_char_count === 0 && !extendedDict && (
              <div className="tiny muted">
                All transcription characters are covered by the pretrained dictionary
                ({compatibility.pretrained_size} chars).
              </div>
            )}
            {extendedDict && (
              <div className="create-row">
                <span className="chip chip-ok">
                  extended · {extendedDict.size} chars (+{extendedDict.added_characters.length})
                </span>
                <span className="tiny muted">
                  Validate/export now use the imported dictionary. A recognition model
                  must be fine-tuned on it before Auto-OCR can emit these characters.
                </span>
                <button
                  className="btn"
                  onClick={() => { setExtendedDict(null); setDictError(null) }}
                  disabled={dictBusy !== ''}
                >
                  Use pretrained
                </button>
              </div>
            )}
          </div>

          <div className="create-row">
            <button
              className="btn"
              onClick={() => void onValidate()}
              disabled={busyAction !== '' || selected.size === 0}
            >
              {busyAction === 'validate' ? 'Validating…' : 'Validate'}
            </button>
            <button
              className="btn"
              onClick={() => void onPreviewSplit()}
              disabled={busyAction !== '' || selected.size === 0}
            >
              {busyAction === 'split' ? 'Previewing…' : 'Preview split'}
            </button>
          </div>

          {validation && (
            <div className="result-block">
              <h3>
                Validation:{' '}
                <span className={`chip ${validation.status === 'ok' ? 'chip-ok' : validation.status === 'failed' ? 'chip-err' : 'chip-warn'}`}>
                  {validation.status}
                </span>
              </h3>
              <IssueList title="Blocking errors" issues={validation.blocking_errors} />
              <IssueList title="Warnings" issues={validation.warnings} />
              <IssueList title="Information" issues={validation.information} />
            </div>
          )}

          {splitPlan && (
            <div className="result-block">
              <h3>Split plan ({splitPlan.strategy}, seed {splitPlan.seed})</h3>
              <table className="kv-table">
                <tbody>
                  {(['train', 'val', 'test'] as const).map((s) => (
                    <tr key={s}>
                      <td>{s}</td>
                      <td>
                        {splitPlan.group_counts[s] ?? 0} images ·{' '}
                        {((splitPlan.achieved_ratios[s] ?? 0) * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <IssueList title="Leakage errors" issues={splitPlan.leakage_errors} />
              {splitPlan.near_duplicate_pairs.length > 0 && (
                <div className="tiny muted">
                  {splitPlan.near_duplicate_pairs.length} near-duplicate pair(s) detected (advisory).
                </div>
              )}
              <IssueList title="Split warnings" issues={splitPlan.warnings} />
            </div>
          )}
        </section>

        {/* ------------------------------------------------ export */}
        <section className="panel">
          <h2>3 · Export</h2>
          <div className="create-row">
            <input
              className="text-input"
              placeholder="Dataset name (e.g. pile-layout-ocr)"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            />
            <input
              className="text-input"
              placeholder="Version (e.g. v1)"
              value={version}
              onChange={(e) => setVersion(e.target.value)}
            />
          </div>
          <div className="create-row">
            <button className="btn primary" onClick={() => void onExport()} disabled={!canExport}>
              {jobBusy ? 'Submitting…' : 'Export dataset'}
            </button>
            {jobActive && (
              <button className="btn danger" onClick={() => void cancelJob()}>Cancel</button>
            )}
          </div>
          <div className="tiny muted">
            Export is frozen: a published version is never overwritten. Re-exporting the same
            version label is rejected (409).
          </div>

          {job && (
            <div className="job-panel">
              <h3>
                Job{' '}
                <span className={`badge ${job.status === 'completed' ? 'status-complete' : job.status === 'failed' || job.status === 'cancelled' ? 'status-failed' : 'status-in_progress'}`}>
                  {job.status}
                </span>
              </h3>
              <div className="muted tiny">{job.progress_message}</div>
              <table className="kv-table">
                <tbody>
                  <tr><td>Dataset / version</td><td>{job.dataset_id} · {job.version}</td></tr>
                  <tr><td>Images processed</td><td>{job.images_processed}</td></tr>
                  <tr><td>Annotations processed</td><td>{job.annotations_processed}</td></tr>
                  <tr><td>Crops generated</td><td>{job.crops_generated}</td></tr>
                  {job.error && <tr><td>Error</td><td className="err-text">{job.error}</td></tr>}
                  {job.dataset_dir && <tr><td>Directory</td><td className="tiny">{job.dataset_dir}</td></tr>}
                </tbody>
              </table>
              {job.status === 'completed' && (
                <div className="create-row">
                  <button
                    className="btn"
                    onClick={() => void api.openDatasetFolder(job.dataset_id, job.version)}
                  >
                    Open folder
                  </button>
                  <a
                    className="btn"
                    href={api.datasetDownloadUrl(job.dataset_id, job.version)}
                  >
                    Download ZIP
                  </a>
                  <button
                    className="btn"
                    onClick={() => void openVersion(job.dataset_id, job.version)}
                  >
                    View reports
                  </button>
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {/* ------------------------------------------------ history */}
      <section className="panel">
        <div className="panel-header">
          <h2>Dataset versions</h2>
          <button className="btn" onClick={() => void loadDatasets()}>Refresh</button>
        </div>
        {datasetsLoading && datasets.length === 0 && <div className="muted">Loading…</div>}
        {!datasets.length && !datasetsLoading && (
          <div className="muted empty-hint">No datasets exported yet.</div>
        )}
        {datasets.map((ds) => (
          <div key={ds.id} className="dataset-row">
            <div className="dataset-name">
              {ds.name}
              {ds.latest_job && <span className="chip">{ds.latest_job}</span>}
            </div>
            <div className="dataset-versions">
              {ds.versions.map((v) => (
                <button
                  key={v.version}
                  className={`chip chip-btn ${selectedVersion?.datasetId === ds.id && selectedVersion?.version === v.version ? 'chip-active' : ''}`}
                  onClick={() => void openVersion(ds.id, v.version)}
                  title={v.dataset_dir}
                >
                  {v.version}
                </button>
              ))}
            </div>
            <div className="muted tiny">{new Date(ds.created_at).toLocaleString()}</div>
          </div>
        ))}

        {selectedVersion && statistics && (
          <div className="result-block">
            <h3>
              Statistics · {selectedVersion.datasetId} · {selectedVersion.version}
            </h3>
            <pre className="report-json">{JSON.stringify(statistics, null, 2)}</pre>

            {previewFiles && (
              <>
                {(['detection', 'recognition', 'exclusions'] as const).map((kind) => {
                  const files = previewFiles[kind] ?? []
                  if (!files.length) return null
                  return (
                    <div key={kind} className="preview-group">
                      <h4>{kind} previews ({files.length})</h4>
                      <div className="preview-grid">
                        {files.map((rel) => (
                          <figure key={rel} className="preview-thumb">
                            <img
                              src={api.datasetFileUrl(selectedVersion.datasetId, selectedVersion.version, rel)}
                              alt={rel}
                              loading="lazy"
                            />
                            <figcaption className="tiny muted">{rel.split('/').pop()}</figcaption>
                          </figure>
                        ))}
                      </div>
                    </div>
                  )
                })}
              </>
            )}

            {exportReport && (
              <>
                <h4>Export report</h4>
                <pre className="report-json">{JSON.stringify(exportReport, null, 2)}</pre>
              </>
            )}
          </div>
        )}
      </section>
    </div>
  )
}