import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../services/api'
import { useTrainingStore } from '../stores/trainingStore'
import type { TrainingOverrideEntry, TrainingRunDetail } from '../types'
import { isTrainingActive } from '../types'

function statusClass(status: string): string {
  if (status === 'completed') return 'badge status-complete'
  if (status === 'running' || status === 'queued') return 'badge status-in_progress'
  if (status === 'failed') return 'badge status-failed'
  return 'badge'
}

function fmtBytes(n?: number | null): string {
  if (n === undefined || n === null) return '—'
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GiB`
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`
  return `${n} B`
}

function OverrideField({
  entry,
  value,
  onChange,
}: {
  entry: TrainingOverrideEntry
  value: string | boolean
  onChange: (v: string | boolean) => void
}) {
  if (entry.type === 'bool') {
    return (
      <label className="checkbox-label">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
        />
        {entry.label ?? entry.key}
      </label>
    )
  }
  const isPair = entry.type === 'pair'
  return (
    <label className="tiny">
      {entry.label ?? entry.key}
      <input
        className="text-input"
        type={isPair ? 'text' : 'number'}
        placeholder={isPair ? 'start, step (vd: 0, 500)' : undefined}
        min={isPair ? undefined : entry.min}
        max={isPair ? undefined : entry.max}
        value={String(value ?? '')}
        onChange={(e) => onChange(e.target.value)}
        style={{ marginLeft: 8, width: isPair ? 140 : 90 }}
      />
    </label>
  )
}

function RunDetailPanel({
  detail,
  busy,
  onStop,
  onStart,
  onResume,
  onExport,
  onOpenFolder,
}: {
  detail: TrainingRunDetail
  busy: string
  onStop: () => void
  onStart: () => void
  onResume: () => void
  onExport: () => void
  onOpenFolder: () => void
}) {
  const logRef = useRef<HTMLPreElement>(null)
  const logs = useTrainingStore((s) => s.logs)
  const active = isTrainingActive(detail.status)

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [logs?.lines.length])

  const m = detail.metrics_latest ?? {}
  const exportInfo = detail.export_info ?? {}
  const best = detail.best_checkpoint ?? {}

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>
          Run <code>{detail.run_id}</code>
        </h2>
        <span className={statusClass(detail.status)}>{detail.status}</span>
        <span className="chip">{detail.kind}</span>
        <span
          className="chip"
          title={
            (detail.task ?? 'det') === 'rec'
              ? 'REC fine-tune — PP-OCRv5_server_rec (đọc nội dung chữ)'
              : 'DET fine-tune — PP-OCRv5_server_det (vị trí chữ)'
          }
        >
          {detail.task ?? 'det'}
        </span>
        {detail.test_only && (
          <span className="chip" title="Synthetic smoke run — never a production candidate">
            TEST-ONLY
          </span>
        )}
        {detail.resumed_from && (
          <span className="chip muted">resume ← {detail.resumed_from}</span>
        )}
        {detail.config_info?.resume_kind && (
          <span
            className="chip"
            title={
              detail.config_info.resume_kind === 'full'
                ? 'Global.checkpoints: official full resume (weights + optimizer + epoch)'
                : 'Global.pretrained_model: weights-only initialization (no .pdopt/.states)'
            }
          >
            {detail.config_info.resume_kind === 'full'
              ? 'full resume'
              : 'continue from weights'}
          </span>
        )}
        <div className="header-spacer" />
        {active && (
          <button
            className="btn danger"
            disabled={busy !== ''}
            onClick={onStop}
          >
            {detail.cancel_requested ? 'Đang dừng…' : 'Stop'}
          </button>
        )}
        {detail.status === 'created' && (
          <button className="btn primary" disabled={busy !== ''} onClick={onStart}>
            Start
          </button>
        )}
        {!active && detail.status !== 'created' && (
          <button
            className="btn"
            disabled={busy !== ''}
            onClick={onResume}
            title={
              detail.full_resume_supported
                ? 'Checkpoint có .pdopt/.states: resume đầy đủ bằng cơ chế chính thức Global.checkpoints'
                : 'Checkpoint không có .pdopt/.states: chỉ khởi tạo lại weights (continue from weights)'
            }
          >
            {detail.full_resume_supported
              ? 'Resume đầy đủ (checkpoint + optimizer + epoch)'
              : 'Continue from weights'}
          </button>
        )}
        <button className="btn" onClick={onOpenFolder}>
          Mở thư mục
        </button>
      </div>

      <p className="muted tiny">{detail.progress_message || detail.error || '—'}</p>
      {detail.error && detail.status === 'failed' && (
        <div className="error-banner">{detail.error.slice(0, 1200)}</div>
      )}

      <div className="train-metrics">
        <div>
          <span className="muted">Epoch</span>{' '}
          <b>
            {detail.epoch || 0}/{detail.total_epochs || '—'}
          </b>
        </div>
        <div>
          <span className="muted">Step</span> <b>{detail.global_step || 0}</b>
        </div>
        <div>
          <span className="muted">Loss</span>{' '}
          <b>{detail.loss ? detail.loss.toFixed(4) : '—'}</b>
        </div>
        <div>
          <span className="muted">LR</span>{' '}
          <b>{detail.lr ? detail.lr.toExponential(2) : '—'}</b>
        </div>
        <div>
          <span className="muted">hmean</span>{' '}
          <b>{m.hmean !== undefined ? String(m.hmean) : '—'}</b>
        </div>
        <div>
          <span className="muted">precision</span>{' '}
          <b>{m.precision !== undefined ? String(m.precision) : '—'}</b>
        </div>
        <div>
          <span className="muted">recall</span>{' '}
          <b>{m.recall !== undefined ? String(m.recall) : '—'}</b>
        </div>
        <div>
          <span className="muted">GPU peak</span>{' '}
          <b>
            {detail.gpu_stats?.max_mem_reserved_mib
              ? `${detail.gpu_stats.max_mem_reserved_mib} MiB`
              : '—'}
          </b>
        </div>
        <div>
          <span className="muted">Duration</span>{' '}
          <b>{detail.duration_s ? `${detail.duration_s}s` : '—'}</b>
        </div>
      </div>

      <h3>Checkpoints</h3>
      {best.path && (
        <p className="tiny">
          Best ({String(best.metric ?? 'hmean')} ={' '}
          {best.value !== undefined && best.value !== null ? String(best.value) : '—'}
          {best.epoch !== undefined && best.epoch !== null
            ? `, epoch ${String(best.epoch)}`
            : ''}
          ): <code>{String(best.path)}</code>
        </p>
      )}
      {best.note && <p className="tiny muted">{String(best.note)}</p>}
      {detail.checkpoints.length === 0 ? (
        <p className="muted tiny">Chưa có checkpoint nào.</p>
      ) : (
        <table className="project-table">
          <thead>
            <tr>
              <th>File</th>
              <th>Kích thước</th>
              <th>Đường dẫn</th>
            </tr>
          </thead>
          <tbody>
            {detail.checkpoints.map((c) => (
              <tr key={c.path}>
                <td>{c.filename}</td>
                <td>{fmtBytes(c.size_bytes)}</td>
                <td className="tiny muted">{c.rel_path ?? c.path}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <h3>Export inference model (05D)</h3>
      {detail.status === 'completed' ? (
        <>
          <p className="tiny muted">
            Chạy <code>tools/export_model.py</code> + verify bằng{' '}
            <code>tools/infer_det.py</code> trên fixture images (polygon toạ độ gốc).
            Run smoke luôn được đánh dấu TEST-ONLY.
          </p>
          <button className="btn primary" disabled={busy !== ''} onClick={onExport}>
            {exportInfo.status === 'running'
              ? 'Đang export…'
              : 'Export + verify inference'}
          </button>
          {exportInfo.status === 'failed' && (
            <div className="error-banner">{String(exportInfo.error ?? 'export failed')}</div>
          )}
          {exportInfo.status === 'ok' && (
            <p className="tiny">
              ✓ Export OK · {String(exportInfo.n_polygons_total ?? '?')} polygon hợp lệ trên{' '}
              {String(exportInfo.n_fixtures ?? '?')} fixture ·{' '}
              <a href={api.trainingFileUrl(detail.run_id, 'export/export_report.json')}>
                export_report.json
              </a>
              {detail.test_only && (
                <>
                  {' · '}
                  <a href={api.trainingFileUrl(detail.run_id, 'export/TEST_ONLY.txt')}>
                    TEST_ONLY.txt
                  </a>
                </>
              )}
            </p>
          )}
        </>
      ) : (
        <p className="muted tiny">Export chỉ khả dụng khi run hoàn tất (completed).</p>
      )}

      <h3>Log (train.log — {logs?.total_lines ?? 0} dòng)</h3>
      <pre className="train-log" ref={logRef}>
        {(logs?.lines ?? []).join('\n') || '(chưa có log)'}
      </pre>

      <h3>Events</h3>
      <ul className="issue-list tiny">
        {detail.events.map((e, i) => (
          <li key={i}>
            <span className={e.level === 'error' ? 'status-failed' : 'muted'}>
              {e.ts?.slice(11, 19) ?? ''}
            </span>{' '}
            [{e.level}] {e.message}
          </li>
        ))}
      </ul>
    </section>
  )
}

export function TrainingPage() {
  const navigate = useNavigate()
  const s = useTrainingStore()
  const [mode, setMode] = useState<'smoke' | 'real'>('smoke')
  const [task, setTask] = useState<'det' | 'rec' | 'both'>('det')
  const [form, setForm] = useState<Record<string, string | boolean>>({})
  const [datasetSel, setDatasetSel] = useState('')
  const [auth, setAuth] = useState({
    authorized: false,
    geometry_review_confirmed: false,
    note: '',
  })

  useEffect(() => {
    void s.loadAll()
    return () => s.reset()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Schema entries filtered by the selected fine-tuning task (rec-only knobs
  // such as Train.sampler.first_bs are hidden — and never submitted — for det;
  // 'both' shows everything since the pair carries both runs' knobs).
  const editableEntries = useMemo(() => {
    const all = s.schema?.editable ?? []
    if (task === 'both') return all
    return all.filter((e) => !e.tasks || e.tasks.includes(task))
  }, [s.schema, task])

  // prefill form with smoke defaults when schema arrives / mode or task switches
  useEffect(() => {
    if (!s.schema) return
    const next: Record<string, string | boolean> = {}
    for (const entry of editableEntries) {
      if (mode === 'smoke' && entry.smoke_default !== undefined) {
        next[entry.key] =
          entry.type === 'bool'
            ? Boolean(entry.smoke_default)
            : Array.isArray(entry.smoke_default)
              ? entry.smoke_default.join(', ')
              : String(entry.smoke_default)
      } else {
        next[entry.key] = entry.type === 'bool' ? false : ''
      }
    }
    setForm(next)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s.schema, mode, task])

  // smoke runs are det-only (the synthetic dataset generator makes det data)
  useEffect(() => {
    if (mode === 'smoke' && task !== 'det') setTask('det')
  }, [mode, task])

  const overrides = useMemo(() => {
    const out: Record<string, unknown> = {}
    for (const entry of editableEntries) {
      const v = form[entry.key]
      if (v === undefined || v === '') continue
      if (entry.type === 'bool') {
        if (v === true) out[entry.key] = true
      } else if (entry.type === 'int') {
        const n = Number(v)
        if (Number.isFinite(n)) out[entry.key] = n
      } else if (entry.type === 'pair') {
        const parts = String(v)
          .split(',')
          .map((x) => Number(x.trim()))
        if (parts.length === 2 && parts.every((n) => Number.isFinite(n))) {
          out[entry.key] = parts
        }
      }
    }
    return out
  }, [form, editableEntries])

  const gpuMemTotal = s.environment?.gpu?.gpus?.[0]?.mem_total_mib as
    | number
    | undefined
  const gpu8gb = typeof gpuMemTotal === 'number' && gpuMemTotal <= 8192
  const batchVal = Number(form['Train.loader.batch_size_per_card'] ?? 0)
  const batchWarn =
    gpu8gb && batchVal > 2 && batchVal > 0
      ? 'Batch > 2 trên GPU 8 GB tại 640×640 vượt ngưỡng an toàn đã chứng minh (05B: peak 7872 MiB, chỉ còn 167 MiB) — rủi ro OOM.'
      : ''

  const preflightPayload = useMemo(
    () => ({
      kind: mode,
      task,
      overrides,
      ...(mode === 'real'
        ? {
            dataset_id: datasetSel.split('|')[0] ?? '',
            dataset_version: datasetSel.split('|')[1] ?? '',
            authorization: auth,
          }
        : {}),
    }),
    [mode, task, overrides, datasetSel, auth]
  )

  const datasetOptions = s.datasetOptions
  const usableOptions = datasetOptions.filter((o) => o.usable_for_training)
  const realReady =
    datasetSel !== '' &&
    auth.authorized &&
    auth.geometry_review_confirmed &&
    auth.note.trim() !== ''
  const preflightOk = s.preflight?.ok === true

  const detail: TrainingRunDetail | null = s.detail
  const busy = s.busy

  return (
    <div className="dataset-page">
      <header className="app-header slim">
        <h1>Training — PP-OCRv5 det/rec fine-tuning</h1>
        <span className="muted">
          Phase 05 · official PaddleOCR subprocess · single GPU trainer
        </span>
        <div className="header-spacer" />
        <button className="btn" onClick={() => navigate('/')}>
          ← Projects
        </button>{' '}
        <button className="btn" onClick={() => navigate('/datasets')}>
          ← Datasets
        </button>{' '}
        <button className="btn" onClick={() => navigate('/evaluation')}>
          Evaluation →
        </button>
      </header>

      {s.error && <div className="error-banner">{s.error}</div>}

      {/* ------------------------------------------------ environment */}
      <section className="panel">
        <div className="panel-header">
          <h2>Môi trường training</h2>
          <div className="header-spacer" />
          <button
            className="btn"
            disabled={s.envLoading}
            onClick={() => void s.loadEnvironment(true)}
          >
            {s.envLoading ? 'Đang probe…' : 'Refresh'}
          </button>
        </div>
        {s.environment ? (
          <div className="train-env">
            <div>
              <span className="muted">Training python</span>{' '}
              <b>
                {s.environment.training_python?.python ?? '—'}
              </b>{' '}
              <span className="tiny muted">
                {s.environment.training_python?.executable ?? ''}
              </span>
            </div>
            <div>
              <span className="muted">Paddle</span>{' '}
              <b>
                {s.environment.training_python?.packages?.['paddlepaddle-gpu'] ??
                  s.environment.training_python?.packages?.['paddlepaddle'] ??
                  'chưa cài'}
              </b>
            </div>
            <div>
              <span className="muted">GPU</span>{' '}
              <b>
                {(s.environment.gpu?.gpus?.[0]?.name as string | undefined) ??
                  'không thấy GPU'}
              </b>{' '}
              <span className="tiny muted">
                {s.environment.gpu?.gpus?.[0]
                  ? `${String(s.environment.gpu.gpus[0].mem_total_mib)} MiB tổng · driver ${String(s.environment.gpu.gpus[0].driver_version)}`
                  : ''}
              </span>
            </div>
            <div>
              <span className="muted">Repo</span>{' '}
              <b className="tiny">
                {String(s.environment.repo?.tag ?? '?')} @{' '}
                {String(s.environment.repo?.commit ?? '?').slice(0, 8)}
              </b>
            </div>
            <div>
              <span className="muted">Disk</span>{' '}
              <b>
                {fmtBytes(
                  s.environment.disk?.free_bytes as number | undefined
                )}
              </b>{' '}
              trống
            </div>
          </div>
        ) : (
          <p className="muted">Chưa có thông tin môi trường.</p>
        )}
        {s.environment && s.environment.warnings.length > 0 && (
          <ul className="issue-list tiny">
            {s.environment.warnings.map((w, i) => (
              <li key={i}>⚠ {w}</li>
            ))}
          </ul>
        )}

        <h3>Base model</h3>
        {s.baseModels.map((m) => (
          <p key={m.name} className="tiny">
            <span className={m.status === 'ok' ? 'badge status-complete' : 'badge status-failed'}>
              {m.status}
            </span>{' '}
            <b>{m.name}</b> · {fmtBytes(m.size_bytes ?? m.expected_size_bytes)} · sha256{' '}
            <code>{(m.sha256 ?? m.expected_sha256 ?? '').slice(0, 16)}…</code>
            {m.note && <span className="muted"> — {m.note}</span>}
          </p>
        ))}
        <button
          className="btn"
          disabled={s.modelsLoading}
          onClick={() => void s.loadBaseModels(true)}
        >
          {s.modelsLoading ? 'Đang verify…' : 'Verify SHA256'}
        </button>
      </section>

      {/* ------------------------------------------------ create run */}
      <section className="panel">
        <div className="panel-header">
          <h2>Tạo run mới</h2>
        </div>
        <p>
          <label className="checkbox-label">
            <input
              type="radio"
              name="train-mode"
              checked={mode === 'smoke'}
              onChange={() => setMode('smoke')}
            />
            Smoke test (dữ liệu tổng hợp, TEST-ONLY)
          </label>{' '}
          <label className="checkbox-label">
            <input
              type="radio"
              name="train-mode"
              checked={mode === 'real'}
              onChange={() => setMode('real')}
            />
            Real fine-tune (dataset đã export)
          </label>
        </p>
        <p>
          <label className="checkbox-label">
            <input
              type="radio"
              name="train-task"
              checked={task === 'det'}
              onChange={() => setTask('det')}
            />
            det — PP-OCRv5_server_det (vị trí chữ)
          </label>{' '}
          <label
            className="checkbox-label"
            title={
              mode === 'smoke'
                ? 'Smoke test chỉ hỗ trợ det (dữ liệu tổng hợp là det)'
                : ''
            }
          >
            <input
              type="radio"
              name="train-task"
              checked={task === 'rec'}
              disabled={mode === 'smoke'}
              onChange={() => setTask('rec')}
            />
            rec — PP-OCRv5_server_rec (đọc nội dung chữ)
          </label>{' '}
          <label
            className="checkbox-label"
            title={
              mode === 'smoke'
                ? 'Smoke test chỉ hỗ trợ det (dữ liệu tổng hợp là det)'
                : 'Tạo + start 2 run: det train trước, rec chạy tuần tự sau (queue 1 GPU)'
            }
          >
            <input
              type="radio"
              name="train-task"
              checked={task === 'both'}
              disabled={mode === 'smoke'}
              onChange={() => setTask('both')}
            />
            cả hai — det + rec (2 runs, chạy tuần tự)
          </label>
        </p>

        {mode === 'real' && (
          <div className="train-real-gate">
            <p className="tiny muted">
              Safety gate: chỉ cho phép fine-tune thật khi (1) có dataset version đã
              export, validation sạch, (2) geometry review hoàn tất, (3) bạn xác nhận
              authorization rõ ràng bên dưới.
            </p>
            <label className="tiny">
              Dataset version
              <select
                className="mini-select"
                value={datasetSel}
                onChange={(e) => setDatasetSel(e.target.value)}
              >
                <option value="">— chọn dataset —</option>
                {usableOptions.map((o) => (
                  <option
                    key={`${o.dataset_id}|${o.version_label}`}
                    value={`${o.dataset_id}|${o.version_label}`}
                  >
                    {o.dataset_id.slice(0, 8)}… / {o.version_label} · det train{' '}
                    {o.det_train_lines} · val {o.det_val_lines}
                    {(o.rec_train_lines ?? 0) > 0 && (
                      <>
                        {' '}· rec train {o.rec_train_lines} · val {o.rec_val_lines}
                      </>
                    )}
                  </option>
                ))}
              </select>
            </label>
            {datasetOptions.some((o) => !o.usable_for_training) && (
              <p className="tiny muted">
                (Một số version bị ẩn vì thiếu det labels hoặc validation còn blocking
                errors.)
              </p>
            )}
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={auth.geometry_review_confirmed}
                onChange={(e) =>
                  setAuth((a) => ({ ...a, geometry_review_confirmed: e.target.checked }))
                }
              />
              Tôi xác nhận geometry review của dataset đã hoàn tất
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={auth.authorized}
                onChange={(e) =>
                  setAuth((a) => ({ ...a, authorized: e.target.checked }))
                }
              />
              Tôi authorization cho phép fine-tune thật (subprocess GPU, ghi checkpoint)
            </label>
            <label className="tiny">
              Ghi chú authorization (bắt buộc)
              <input
                className="text-input"
                style={{ width: 420 }}
                value={auth.note}
                onChange={(e) => setAuth((a) => ({ ...a, note: e.target.value }))}
                placeholder="vd: đồng ý fine-tune PP-OCRv5_server_det trên dataset v1 ngày …"
              />
            </label>
          </div>
        )}

        <h3>Tham số training (whitelist — kiến trúc/loss/transforms là official, cố định)</h3>
        <div className="train-params">
          {editableEntries.map((entry) => (
            <OverrideField
              key={entry.key}
              entry={entry}
              value={form[entry.key] ?? (entry.type === 'bool' ? false : '')}
              onChange={(v) => setForm((f) => ({ ...f, [entry.key]: v }))}
            />
          ))}
        </div>
        {task !== 'det' && (
          <p className="tiny muted">
            Run rec dùng MultiScaleSampler (batch co giãn theo tỉ lệ ảnh):{' '}
            <code>Train.loader.batch_size_per_card</code> bị bỏ qua với rec — điều
            khiển bộ nhớ của run rec bằng <code>Train.sampler.first_bs</code>{' '}
            (batch tại scale 320×32; scale khác scale theo diện tích).
          </p>
        )}
        {batchWarn && <div className="error-banner">{batchWarn}</div>}

        {s.schema && (
          <details className="tiny muted">
            <summary>Tham số hệ thống tự động & mục không hỗ trợ</summary>
            <p>System: {s.schema.system.join(', ')}</p>
            <ul>
              {s.schema.unsupported.map((u) => (
                <li key={u.key}>
                  <code>{u.key}</code> — {u.reason}
                </li>
              ))}
            </ul>
          </details>
        )}

        <p>
          <button
            className="btn"
            disabled={s.preflightLoading || (mode === 'real' && !realReady)}
            onClick={() => void s.runPreflight(preflightPayload)}
            title={mode === 'real' && !realReady ? 'Hoàn tất dataset + authorization trước' : ''}
          >
            {s.preflightLoading ? 'Đang preflight…' : 'Preflight checks'}
          </button>
          {' '}
          {mode === 'smoke' ? (
            <button
              className="btn primary"
              disabled={busy !== ''}
              onClick={() => void s.createSmokeRun(overrides)}
            >
              {busy === 'smoke' ? 'Đang tạo…' : 'Chạy smoke test (TEST-ONLY)'}
            </button>
          ) : (
            <button
              className="btn primary"
              disabled={busy !== '' || !realReady || !preflightOk}
              onClick={() =>
                void s.createRealRun({
                  kind: 'real',
                  task,
                  overrides,
                  dataset_id: datasetSel.split('|')[0] ?? '',
                  dataset_version: datasetSel.split('|')[1] ?? '',
                  authorization: auth,
                })
              }
              title={!preflightOk ? 'Cần preflight pass trước' : ''}
            >
              {busy === 'create' ? 'Đang tạo…' : 'Tạo + start real run'}
            </button>
          )}
        </p>

        {s.preflight && (
          <ul className="issue-list tiny">
            {s.preflight.checks.map((c) => (
              <li key={c.name}>
                {c.ok ? '✓' : c.blocking ? '✗' : '⚠'} <code>{c.name}</code> — {c.detail}
              </li>
            ))}
            {s.preflight.ok ? (
              <li>→ Preflight PASS{mode === 'real' ? ' (có thể tạo real run)' : ''}</li>
            ) : (
              <li className="status-failed">→ Preflight FAIL — xem các mục ✗</li>
            )}
          </ul>
        )}
      </section>

      {/* ------------------------------------------------ runs list */}
      <section className="panel">
        <div className="panel-header">
          <h2>Runs</h2>
          <div className="header-spacer" />
          <button className="btn" disabled={s.runsLoading} onClick={() => void s.loadRuns()}>
            Refresh
          </button>
        </div>
        {s.runs.length === 0 ? (
          <p className="muted">Chưa có run nào.</p>
        ) : (
          <table className="project-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Kind</th>
                <th>Task</th>
                <th>Status</th>
                <th>Epoch</th>
                <th>Duration</th>
                <th>Tạo lúc</th>
              </tr>
            </thead>
            <tbody>
              {s.runs.map((r) => (
                <tr
                  key={r.run_id}
                  className={r.run_id === s.selectedRunId ? 'selected' : ''}
                  onClick={() => void s.selectRun(r.run_id)}
                  style={{ cursor: 'pointer' }}
                >
                  <td>
                    <code className="tiny">{r.run_id}</code>
                    {r.test_only && (
                      <span className="chip" style={{ marginLeft: 6 }}>
                        TEST-ONLY
                      </span>
                    )}
                  </td>
                  <td>{r.kind}</td>
                  <td>{r.task ?? 'det'}</td>
                  <td>
                    <span className={statusClass(r.status)}>{r.status}</span>
                  </td>
                  <td>
                    {r.epoch || 0}/{r.total_epochs || '—'}
                  </td>
                  <td>{r.duration_s ? `${r.duration_s}s` : '—'}</td>
                  <td className="tiny muted">{r.created_at?.slice(0, 19).replace('T', ' ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      {/* ------------------------------------------------ detail */}
      {detail && (
        <RunDetailPanel
          detail={detail}
          busy={busy}
          onStop={() => void s.stopRun(detail.run_id)}
          onStart={() => void s.startRun(detail.run_id)}
          onResume={() => void s.resumeRun(detail.run_id)}
          onExport={() => void s.exportInference(detail.run_id)}
          onOpenFolder={() => void s.openFolder(detail.run_id)}
        />
      )}
    </div>
  )
}