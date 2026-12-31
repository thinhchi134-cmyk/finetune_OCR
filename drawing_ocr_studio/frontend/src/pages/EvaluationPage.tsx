import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../services/api'
import { useEvaluationStore } from '../stores/evaluationStore'
import type { EvalErrorEntry, EvalModelOption } from '../types'
import { FP_REVIEW_TAXONOMY, RESOLUTION_CANDIDATES, isEvaluationActive } from '../types'

function statusClass(status: string): string {
  if (status === 'completed') return 'badge status-complete'
  if (status === 'failed') return 'badge status-failed'
  if (isEvaluationActive(status)) return 'badge status-in_progress'
  if (status === 'blocked') return 'badge status-failed'
  if (status === 'cancelled') return 'badge'
  return 'badge'
}

function fmtNum(v: unknown, digits = 4): string {
  if (typeof v === 'number') return v.toFixed(digits)
  return String(v ?? '—')
}

function officialRows(official: Record<string, unknown> | undefined): Array<[string, string]> {
  if (!official) return []
  return Object.entries(official)
    .filter(([, v]) => typeof v === 'number')
    .map(([k, v]) => [k, fmtNum(v)])
}

// ---------------------------------------------------------------- create form

function CreateRunPanel() {
  const s = useEvaluationStore()
  const [datasetSel, setDatasetSel] = useState('')
  const [selectedModels, setSelectedModels] = useState<string[]>([])
  const [baseline, setBaseline] = useState('')
  const [partition, setPartition] = useState<'val' | 'test'>('val')
  const [authorized, setAuthorized] = useState(false)
  const [authNote, setAuthNote] = useState('')
  const [mode, setMode] = useState<'A' | 'B'>('A')
  const [modelConfigs, setModelConfigs] = useState<Record<string, string>>({})
  const [resolution, setResolution] = useState<string>('1920')
  const [thresh, setThresh] = useState('0.3')
  const [boxThresh, setBoxThresh] = useState('0.6')
  const [unclip, setUnclip] = useState('1.5')
  const [repeats, setRepeats] = useState('1')
  const [rbEnabled, setRbEnabled] = useState(false)
  const [rbCandidates, setRbCandidates] = useState<string[]>(['960', '1920', 'native'])

  const dataset = s.datasets.find((d) => `${d.dataset_id}@${d.version_label}` === datasetSel)

  useEffect(() => {
    if (dataset) void s.loadModels(dataset.dataset_id, dataset.version_label)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetSel])

  const models: EvalModelOption[] = s.models
  const toggleModel = (id: string) => {
    setSelectedModels((prev) => {
      const next = prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
      if (!next.includes(baseline)) setBaseline(next[0] ?? '')
      return next
    })
  }

  const ready =
    dataset !== undefined &&
    dataset.usable_for_evaluation &&
    selectedModels.length > 0 &&
    selectedModels.includes(baseline) &&
    (partition !== 'test' || (authorized && authNote.trim() !== '')) &&
    (mode !== 'B' ||
      selectedModels.every((id) => {
        const raw = modelConfigs[id]
        if (!raw || !raw.trim()) return false
        try {
          JSON.parse(raw)
          return true
        } catch {
          return false
        }
      }))

  const create = async () => {
    if (!dataset) return
    const res: string | number = resolution === 'native' ? 'native' : Number(resolution)
    const run = await s.createRun({
      dataset_id: dataset.dataset_id,
      dataset_version: dataset.version_label,
      partition,
      mode,
      models: selectedModels.map((id) => ({
        model_id: id,
        ...(mode === 'B' ? { config: JSON.parse(modelConfigs[id] || '{}') } : {}),
      })),
      baseline_model_id: baseline,
      resolution: res,
      thresh: Number(thresh),
      box_thresh: Number(boxThresh),
      unclip_ratio: Number(unclip),
      repeats: Number(repeats),
      resolution_benchmark: {
        enabled: rbEnabled && partition === 'val',
        candidates: rbEnabled && partition === 'val'
          ? rbCandidates.map((c) => (c === 'native' ? 'native' : Number(c)))
          : [],
      },
      ...(partition === 'test'
        ? { test_authorization: { authorized, note: authNote } }
        : {}),
    })
    if (run) {
      setSelectedModels([])
      setBaseline('')
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>Tạo run đánh giá</h2>
        <span className="muted">
          Metric chính thức chỉ từ PaddleOCR evaluator — adapter chỉ mang tính chẩn đoán
        </span>
      </div>

      <div className="train-env">
        <label className="tiny">
          Dataset version (bất biến)
          <select
            className="text-input"
            value={datasetSel}
            onChange={(e) => setDatasetSel(e.target.value)}
          >
            <option value="">— chọn —</option>
            {s.datasets.map((d) => (
              <option
                key={`${d.dataset_id}@${d.version_label}`}
                value={`${d.dataset_id}@${d.version_label}`}
                disabled={!d.usable_for_evaluation}
              >
                {d.version_label} · val {d.det_val_lines} / test {d.det_test_lines} ảnh
                {d.blocking_errors > 0 ? ` · ${d.blocking_errors} blocking` : ''}
                {d.usable_for_evaluation ? '' : ' (không dùng được)'}
              </option>
            ))}
          </select>
        </label>

        <label className="tiny">
          Partition
          <select
            className="text-input"
            value={partition}
            onChange={(e) => setPartition(e.target.value as 'val' | 'test')}
          >
            <option value="val">val</option>
            <option value="test">test (held-out — cần authorization)</option>
          </select>
        </label>

        <label className="tiny">
          Mode
          <select
            className="text-input"
            value={mode}
            onChange={(e) => setMode(e.target.value as 'A' | 'B')}
          >
            <option value="A">A — cấu hình kiểm soát (một config chung)</option>
            <option value="B">B — cấu hình triển khai (mỗi model một config)</option>
          </select>
        </label>

        <label className="tiny">
          Resolution
          <select
            className="text-input"
            value={resolution}
            onChange={(e) => setResolution(e.target.value)}
          >
            {RESOLUTION_CANDIDATES.map((c) => (
              <option key={String(c)} value={String(c)}>
                {c}
              </option>
            ))}
          </select>
        </label>

        <label className="tiny">
          thresh
          <input className="text-input" style={{ width: 80 }} value={thresh}
            onChange={(e) => setThresh(e.target.value)} />
        </label>
        <label className="tiny">
          box_thresh
          <input className="text-input" style={{ width: 80 }} value={boxThresh}
            onChange={(e) => setBoxThresh(e.target.value)} />
        </label>
        <label className="tiny">
          unclip_ratio
          <input className="text-input" style={{ width: 80 }} value={unclip}
            onChange={(e) => setUnclip(e.target.value)} />
        </label>
        <label className="tiny">
          repeats
          <input className="text-input" style={{ width: 60 }} value={repeats}
            onChange={(e) => setRepeats(e.target.value)} />
        </label>
      </div>

      {partition === 'test' && (
        <div className="panel" style={{ margin: '8px 0' }}>
          <label className="checkbox-label">
            <input type="checkbox" checked={authorized}
              onChange={(e) => setAuthorized(e.target.checked)} />
            Tôi xác nhận được phép dùng tập test held-out cho đánh giá này
          </label>
          <input
            className="text-input"
            style={{ width: '100%' }}
            placeholder="Ghi chú authorization (bắt buộc)"
            value={authNote}
            onChange={(e) => setAuthNote(e.target.value)}
          />
        </div>
      )}

      <h3>Model ({s.modelsLoading ? 'đang tải…' : `${models.length}`})</h3>
      {models.length === 0 && !s.modelsLoading && (
        <p className="muted">
          Chưa có model nào — cần ít nhất một Phase 05 export inference hoặc base
          checkpoint đã verify (sẽ được prepare-export tự động trước khi eval).
        </p>
      )}
      {models.map((m) => (
        <div key={m.model_id} style={{ marginBottom: 6 }}>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={selectedModels.includes(m.model_id)}
              onChange={() => toggleModel(m.model_id)}
            />
            <code>{m.model_id}</code>
            {m.test_only && (
              <span className="chip" title="Không bao giờ là production candidate">
                TEST-ONLY
              </span>
            )}
            {m.needs_prepare_export && (
              <span className="chip muted">checkpoint → prepare-export</span>
            )}
            {m.contaminated && (
              <span className="chip status-failed" title="Model đã train trên chính dataset này">
                NHIỄM
              </span>
            )}
            {m.independence === 'unknown' && (
              <span className="chip muted">independence: unknown</span>
            )}
          </label>
          {selectedModels.includes(m.model_id) && mode === 'B' && (
            <textarea
              className="text-input"
              style={{ width: '100%', minHeight: 48, fontFamily: 'monospace' }}
              placeholder='{"thresh": 0.3, "box_thresh": 0.6} — override inference cho model này'
              value={modelConfigs[m.model_id] ?? ''}
              onChange={(e) =>
                setModelConfigs((prev) => ({ ...prev, [m.model_id]: e.target.value }))
              }
            />
          )}
          {selectedModels.includes(m.model_id) && (
            <label className="checkbox-label" style={{ marginLeft: 20 }}>
              <input
                type="radio"
                name="baseline"
                checked={baseline === m.model_id}
                onChange={() => setBaseline(m.model_id)}
              />
              <span className="tiny">baseline (so sánh regression)</span>
            </label>
          )}
        </div>
      ))}

      {partition === 'val' && (
        <label className="checkbox-label">
          <input type="checkbox" checked={rbEnabled}
            onChange={(e) => setRbEnabled(e.target.checked)} />
          Resolution benchmark (chỉ val — validate-only)
        </label>
      )}
      {rbEnabled && partition === 'val' && (
        <div>
          {RESOLUTION_CANDIDATES.map((c) => (
            <label key={String(c)} className="checkbox-label" style={{ marginRight: 10 }}>
              <input
                type="checkbox"
                checked={rbCandidates.includes(String(c))}
                onChange={(e) =>
                  setRbCandidates((prev) =>
                    e.target.checked
                      ? [...prev, String(c)]
                      : prev.filter((x) => x !== String(c))
                  )
                }
              />
              {c}
            </label>
          ))}
        </div>
      )}

      <div style={{ marginTop: 10 }}>
        <button className="btn primary" disabled={!ready || s.busy !== ''}
          onClick={() => void create()}>
          {s.busy === 'create' ? 'Đang tạo…' : 'Tạo run đánh giá'}
        </button>
      </div>
    </section>
  )
}

// ---------------------------------------------------------------- run detail

function RunDetailPanel() {
  const s = useEvaluationStore()
  const logRef = useRef<HTMLPreElement>(null)
  const detail = s.detail

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [s.logs?.lines.length])

  if (!detail) return null
  const active = isEvaluationActive(detail.status)
  const metrics = (s.metrics ?? detail.metrics_summary ?? {}) as Record<string, unknown>
  const modelSummaries = Array.isArray(metrics.models)
    ? (metrics.models as Array<Record<string, unknown>>)
    : []

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>
          Run <code>{detail.run_id}</code>
        </h2>
        <span className={statusClass(detail.status)}>{detail.status}</span>
        <span className="chip">{detail.partition}</span>
        <span className="chip">mode {detail.mode}</span>
        {detail.any_test_only && (
          <span className="chip" title="Chứa model TEST-ONLY — không dùng làm production candidate">
            TEST-ONLY
          </span>
        )}
        <div className="header-spacer" />
        {active && (
          <button className="btn danger" disabled={s.busy !== ''}
            onClick={() => void s.cancelRun(detail.run_id)}>
            {detail.cancel_requested ? 'Đang dừng…' : 'Cancel'}
          </button>
        )}
        {(detail.status === 'created' || detail.status === 'blocked') && (
          <button className="btn primary" disabled={s.busy !== ''}
            onClick={() => void s.startRun(detail.run_id)}>
            Start
          </button>
        )}
        <button className="btn" onClick={() => void s.openFolder(detail.run_id)}>
          Open folder
        </button>
      </div>

      {detail.status === 'blocked' && detail.error && (
        <div className="error-banner">{detail.error}</div>
      )}
      {(detail.status === 'failed' || detail.status === 'cancelled') &&
        detail.error && (
          <p className="muted" style={{ whiteSpace: 'pre-wrap' }}>{detail.error}</p>
        )}

      {active && (
        <div className="train-env">
          <div>
            <span className="muted">Tiến trình</span>{' '}
            <b>
              {detail.processed_images}/{detail.total_images}
            </b>{' '}
            <span className="tiny muted">
              stage: {detail.status}
              {detail.current_model ? ` · model: ${detail.current_model}` : ''}
            </span>
          </div>
          <div className="tiny muted">{detail.progress_message}</div>
        </div>
      )}

      <h3>Sự kiện</h3>
      <ul className="tiny" style={{ maxHeight: 160, overflowY: 'auto' }}>
        {detail.events.map((e, i) => (
          <li key={i}>
            <span className="muted">{e.ts}</span>{' '}
            <b>{e.level}</b> {e.message}
          </li>
        ))}
      </ul>

      <h3>Log</h3>
      <pre
        ref={logRef}
        style={{
          maxHeight: 220,
          overflowY: 'auto',
          background: '#111',
          color: '#eee',
          padding: 8,
          fontSize: 11,
        }}
      >
        {(s.logs?.lines ?? []).join('\n')}
      </pre>

      {detail.status === 'completed' && (
        <>
          <h3>Metric chính thức (official PaddleOCR evaluator)</h3>
          {metrics.complete === false && (
            <p className="muted">
              Run hoàn tất kèm cảnh báo (complete=false) — xem warnings từng model.
            </p>
          )}
          {modelSummaries.map((m) => (
            <div key={String(m.model_id)} style={{ marginBottom: 8 }}>
              <b>
                <code>{String(m.model_id)}</code>
              </b>{' '}
              {m.test_only ? (
                <span className="chip">TEST-ONLY</span>
              ) : null}
              <table className="table" style={{ marginTop: 4 }}>
                <thead>
                  <tr>
                    <th>metric</th>
                    <th>giá trị</th>
                  </tr>
                </thead>
                <tbody>
                  {officialRows(m.official as Record<string, unknown>).map(([k, v]) => (
                    <tr key={k}>
                      <td>{k}</td>
                      <td>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {Array.isArray(m.warnings) && m.warnings.length > 0 && (
                <p className="tiny muted">warnings: {m.warnings.join('; ')}</p>
              )}
            </div>
          ))}
          {typeof metrics.hard_case_count === 'number' && (
            <p className="tiny muted">
              Hard-case queue: {String(metrics.hard_case_count)} mục (xem bên dưới).
            </p>
          )}
        </>
      )}
    </section>
  )
}

// ------------------------------------------------------------- error review

function ErrorEntryRow({ entry, runId }: { entry: EvalErrorEntry; runId: string }) {
  const s = useEvaluationStore()
  const [open, setOpen] = useState(false)
  const [labels, setLabels] = useState<string[]>(entry.review_labels ?? [])
  const [note, setNote] = useState(entry.review_note ?? '')

  const toggle = (l: string) =>
    setLabels((prev) => (prev.includes(l) ? prev.filter((x) => x !== l) : [...prev, l]))

  return (
    <div style={{ borderBottom: '1px solid #333', padding: '4px 0' }}>
      <label className="checkbox-label">
        <input type="checkbox" checked={open} onChange={(e) => setOpen(e.target.checked)} />
        <code className="tiny">{entry.error_id}</code>
        <span className="chip">{entry.side ?? '—'}</span>
        {entry.status && (
          <span
            className="chip"
            title="Trạng thái chính thức (TP/FP/FN) — metric lấy từ evaluator official"
            style={{
              background:
                entry.status === 'tp' ? '#1d4d2b' :
                entry.status === 'fp' || entry.status === 'fn' ? '#5a2330' : '#333',
            }}
          >
            {entry.status.toUpperCase()}
          </span>
        )}
        {(entry.categories ?? []).map((c) => (
          <span key={c} className="chip muted">{c}</span>
        ))}
        {entry.review_status === 'reviewed' ? (
          <span className="chip status-complete">đã review</span>
        ) : (
          <span className="chip">pending</span>
        )}
      </label>
      {open && (
        <div style={{ marginLeft: 20 }}>
          <p className="tiny muted">
            image: {entry.image_id} · model: <code>{entry.model_id}</code>
            {entry.polygon ? ` · polygon ${entry.polygon.length} điểm` : ''}
          </p>
          <div>
            {FP_REVIEW_TAXONOMY.map((l) => (
              <label key={l} className="checkbox-label tiny" style={{ marginRight: 8 }}>
                <input type="checkbox" checked={labels.includes(l)}
                  onChange={() => toggle(l)} />
                {l}
              </label>
            ))}
          </div>
          <input
            className="text-input"
            style={{ width: '100%', margin: '4px 0' }}
            placeholder="Ghi chú review (tuỳ chọn)"
            value={note}
            onChange={(e) => setNote(e.target.value)}
          />
          <button
            className="btn"
            disabled={s.busy !== ''}
            onClick={() =>
              void s.reviewError(runId, {
                model_id: entry.model_id,
                error_id: entry.error_id,
                labels,
                note,
              })
            }
          >
            Lưu review
          </button>
          {(entry.review_history ?? []).length > 0 && (
            <ul className="tiny muted">
              {(entry.review_history ?? []).map((h, i) => (
                <li key={i}>
                  {h.ts}: [{h.labels.join(', ') || '—'}] {h.note}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}

function ErrorsPanel() {
  const s = useEvaluationStore()
  const [modelFilter, setModelFilter] = useState('')
  const [imageFilter, setImageFilter] = useState('')
  const [categoryFilter, setCategoryFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const detail = s.detail

  const categories = [...new Set(s.errors.flatMap((e) => e.categories ?? []))].sort()
  const modelIds = [...new Set(s.errors.map((e) => e.model_id))].sort()
  const statusCounts = s.errors.reduce<Record<string, number>>((acc, e) => {
    const k = e.status ?? '—'
    acc[k] = (acc[k] ?? 0) + 1
    return acc
  }, {})

  if (!detail || detail.status !== 'completed') return null

  const filtered = s.errors.filter(
    (e) =>
      (!modelFilter || e.model_id === modelFilter) &&
      (!imageFilter || e.image_id.includes(imageFilter)) &&
      (!categoryFilter || (e.categories ?? []).includes(categoryFilter)) &&
      (!statusFilter || e.status === statusFilter)
  )

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>Error registry & human review</h2>
        <span className="muted">
          Review chỉ ghi metadata — không tự động sửa dữ liệu
        </span>
      </div>
      <div className="train-env">
        <label className="tiny">
          model
          <select className="text-input" value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}>
            <option value="">(tất cả)</option>
            {modelIds.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </label>
        <label className="tiny">
          image
          <input className="text-input" value={imageFilter}
            onChange={(e) => setImageFilter(e.target.value)} />
        </label>
        <label className="tiny">
          category
          <select className="text-input" value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}>
            <option value="">(tất cả)</option>
            {categories.map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        </label>
        <label className="tiny">
          trạng thái official
          <select className="text-input" value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="">
              (tất cả — {Object.entries(statusCounts)
                .map(([k, n]) => `${k}:${n}`).join(' ')})
            </option>
            {['tp', 'fp', 'fn', 'ignore', 'invalid'].map((st) => (
              <option key={st} value={st}>{st.toUpperCase()}</option>
            ))}
          </select>
        </label>
      </div>
      <p className="tiny muted">
        Mọi record TP/FP/FN chính thức (parity với evaluator official) + chẩn đoán
        hình học bổ sung; lọc theo trạng thái ở trên.
      </p>
      <div style={{ maxHeight: 360, overflowY: 'auto' }}>
        {filtered.length === 0 && <p className="muted">Không có record nào.</p>}
        {filtered.map((e) => (
          <ErrorEntryRow key={`${e.model_id}:${e.error_id}`} entry={e}
            runId={detail.run_id} />
        ))}
      </div>
      <h3>Hard-case queue</h3>
      <button className="btn" disabled={s.busy !== ''}
        onClick={() => void s.exportHardCases(detail.run_id, 'json')}>
        Export hard_cases.json
      </button>{' '}
      <button className="btn" disabled={s.busy !== ''}
        onClick={() => void s.exportHardCases(detail.run_id, 'csv')}>
        Export hard_cases.csv
      </button>
    </section>
  )
}

// ------------------------------------------------------- images & artifacts

function ImagesPanel() {
  const s = useEvaluationStore()
  const detail = s.detail
  const [modelFilter, setModelFilter] = useState('')
  if (!detail || detail.status !== 'completed') return null
  const modelIds = [...new Set(s.images.map((i) => i.model_id))].sort()
  const filtered = s.images.filter(
    (i) => !modelFilter || i.model_id === modelFilter
  )
  return (
    <section className="panel">
      <div className="panel-header">
        <h2>Kết quả theo ảnh + overlay</h2>
        <select className="text-input" value={modelFilter}
          onChange={(e) => setModelFilter(e.target.value)}>
          <option value="">(tất cả model)</option>
          {modelIds.map((m) => (
            <option key={m} value={m}>{m}</option>
          ))}
        </select>
      </div>
      <div style={{ maxHeight: 300, overflowY: 'auto' }}>
        {filtered.map((i) => (
          <div key={`${i.model_id}:${i.image_id}`} style={{ marginBottom: 4 }}>
            <b className="tiny">{i.image_id}</b>{' '}
            <span className="muted tiny">
              ({i.model_id}){' '}
              {i.official
                ? Object.entries(i.official)
                    .filter(([, v]) => typeof v === 'number')
                    .map(([k, v]) => `${k}=${fmtNum(v, 3)}`)
                    .join(' ')
                : ''}
            </span>
            {i.overlays.map((rel) => (
              <a
                key={rel}
                className="tiny"
                style={{ marginRight: 6 }}
                href={api.evaluationFileUrl(detail.run_id, rel)}
                target="_blank"
                rel="noreferrer"
              >
                {rel.split('/').pop()}
              </a>
            ))}
          </div>
        ))}
      </div>
    </section>
  )
}

// ---------------------------------------------------------------- comparison

function ComparePanel() {
  const s = useEvaluationStore()
  const [other, setOther] = useState('')
  const detail = s.detail
  if (!detail || detail.status !== 'completed') return null
  const others = s.runs.filter(
    (r) => r.run_id !== detail.run_id && r.status === 'completed'
  )
  const cmp = s.comparison
  return (
    <section className="panel">
      <div className="panel-header">
        <h2>So sánh run</h2>
        <select className="text-input" value={other}
          onChange={(e) => setOther(e.target.value)}>
          <option value="">— chọn run để so sánh —</option>
          {others.map((r) => (
            <option key={r.run_id} value={r.run_id}>
              {r.run_id} · {r.dataset_version} · {r.partition}
            </option>
          ))}
        </select>
        <button className="btn" disabled={!other || s.busy !== ''}
          onClick={() => void s.compareWith(other)}>
          So sánh
        </button>
        {cmp && (
          <button className="btn" onClick={() => s.clearComparison()}>Xóa</button>
        )}
      </div>
      {cmp && (
        <div>
          <p className="tiny">
            compatible: <b>{cmp.compatible ? 'có' : 'không'}</b>
            {cmp.notes.length > 0 && ` · ${cmp.notes.join('; ')}`}
            {cmp.same_config_hash ? ' · cùng config hash' : ' · khác config hash'}
          </p>
          {cmp.runs.map((r, idx) => {
            const m = (cmp.metrics[idx] ?? {}) as Record<string, unknown>
            const modelSummaries = Array.isArray(m.models)
              ? (m.models as Array<Record<string, unknown>>)
              : []
            return (
              <div key={r.run_id}>
                <b className="tiny">
                  <code>{r.run_id}</code> ({r.dataset_version}/{r.partition})
                </b>
                <table className="table">
                  <thead>
                    <tr>
                      <th>model</th>
                      <th>metrics</th>
                    </tr>
                  </thead>
                  <tbody>
                    {modelSummaries.map((ms) => (
                      <tr key={String(ms.model_id)}>
                        <td><code className="tiny">{String(ms.model_id)}</code></td>
                        <td className="tiny">
                          {officialRows(ms.official as Record<string, unknown>)
                            .map(([k, v]) => `${k}=${v}`)
                            .join('  ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}

// -------------------------------------------------------------------- page

export function EvaluationPage() {
  const s = useEvaluationStore()
  const navigate = useNavigate()

  useEffect(() => {
    void s.loadAll()
    return () => s.reset()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const cap = s.capabilities
  const gpuLock = cap?.gpu_lock

  return (
    <div className="dataset-page">
      <header className="app-header slim">
        <h1>Evaluation — Detection &amp; Model Comparison</h1>
        <span className="muted">
          Phase 06 · official PaddleOCR evaluator · subprocess tách biệt · GPU
          lock chia sẻ
        </span>
        <div className="header-spacer" />
        <button className="btn" onClick={() => navigate('/')}>
          ← Projects
        </button>{' '}
        <button className="btn" onClick={() => navigate('/datasets')}>
          ← Datasets
        </button>{' '}
        <button className="btn" onClick={() => navigate('/training')}>
          ← Training
        </button>
      </header>

      {s.error && <div className="error-banner">{s.error}</div>}

      <section className="panel">
        <div className="panel-header">
          <h2>Trạng thái hệ thống</h2>
          <div className="header-spacer" />
          <button className="btn" onClick={() => void s.loadCapabilities()}>
            Refresh
          </button>
        </div>
        {cap ? (
          <div className="train-env">
            <div>
              <span className="muted">Worker script</span>{' '}
              <b>{cap.worker_script_exists ? 'OK' : 'THIẾU'}</b>{' '}
              <span className="tiny muted">{cap.worker_script}</span>
            </div>
            <div>
              <span className="muted">GPU lock</span>{' '}
              <b>{gpuLock ? `bị giữ bởi ${String(gpuLock.owner ?? '?')}` : 'trống'}</b>
            </div>
          </div>
        ) : (
          <p className="muted">Đang tải…</p>
        )}
      </section>

      <CreateRunPanel />

      <section className="panel">
        <div className="panel-header">
          <h2>Runs</h2>
          <div className="header-spacer" />
          <button className="btn" disabled={s.runsLoading}
            onClick={() => void s.loadRuns()}>
            Refresh
          </button>
        </div>
        {s.runs.length === 0 ? (
          <p className="muted">Chưa có run đánh giá nào.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>run_id</th>
                <th>status</th>
                <th>dataset</th>
                <th>partition</th>
                <th>models</th>
                <th>tiến trình</th>
                <th>tạo lúc</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {s.runs.map((r) => (
                <tr key={r.run_id}
                  className={r.run_id === s.selectedRunId ? 'selected' : undefined}
                  onClick={() => void s.selectRun(r.run_id)}
                  style={{ cursor: 'pointer' }}>
                  <td><code className="tiny">{r.run_id}</code></td>
                  <td><span className={statusClass(r.status)}>{r.status}</span></td>
                  <td className="tiny">{r.dataset_version}</td>
                  <td className="tiny">{r.partition}</td>
                  <td className="tiny">
                    {r.models.map((m) => m.model_id).join(', ')}
                    {r.any_test_only ? ' (TEST-ONLY)' : ''}
                  </td>
                  <td className="tiny">
                    {isEvaluationActive(r.status)
                      ? `${r.processed_images}/${r.total_images}`
                      : r.status}
                  </td>
                  <td className="tiny">{r.created_at?.slice(0, 19).replace('T', ' ')}</td>
                  <td>
                    {(r.status === 'created' || r.status === 'blocked') && (
                      <button className="btn" onClick={(e) => {
                        e.stopPropagation()
                        void s.startRun(r.run_id)
                      }}>
                        Start
                      </button>
                    )}
                    {isEvaluationActive(r.status) && (
                      <button className="btn danger" onClick={(e) => {
                        e.stopPropagation()
                        void s.cancelRun(r.run_id)
                      }}>
                        Cancel
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {s.detail && <RunDetailPanel />}
      <ErrorsPanel />
      <ImagesPanel />
      <ComparePanel />
    </div>
  )
}