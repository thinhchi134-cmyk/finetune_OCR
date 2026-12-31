import { create } from 'zustand'
import { api } from '../services/api'
import type {
  EvalArtifact,
  EvalCapabilities,
  EvalComparison,
  EvalCreatePayload,
  EvalDatasetOption,
  EvalErrorEntry,
  EvalImageResult,
  EvalLogs,
  EvalModelOption,
  EvalProgress,
  EvalRunDetail,
  EvalRunSummary,
} from '../types'
import { isEvaluationActive } from '../types'

interface EvaluationState {
  // reference data
  capabilities: EvalCapabilities | null
  datasets: EvalDatasetOption[]
  models: EvalModelOption[]
  modelsLoading: boolean

  // runs
  runs: EvalRunSummary[]
  runsLoading: boolean
  error: string | null
  busy: string

  // selected run
  selectedRunId: string | null
  detail: EvalRunDetail | null
  logs: EvalLogs | null
  logOffset: number
  progress: EvalProgress | null

  // results (loaded when the run completes)
  metrics: Record<string, unknown> | null
  images: EvalImageResult[]
  errors: EvalErrorEntry[]
  artifacts: EvalArtifact[]
  comparison: EvalComparison | null

  _runPoll: number | null
  _logPoll: number | null

  loadCapabilities: () => Promise<void>
  loadDatasets: () => Promise<void>
  loadModels: (datasetId?: string, versionLabel?: string) => Promise<void>
  loadRuns: () => Promise<void>
  loadAll: () => Promise<void>

  selectRun: (runId: string | null) => Promise<void>
  refreshDetail: () => Promise<void>
  startRunPolling: (runId: string) => void
  stopRunPolling: () => void

  fetchLogs: (reset?: boolean) => Promise<void>
  startLogPolling: (runId: string) => void
  stopLogPolling: () => void

  loadResults: (runId: string) => Promise<void>
  compareWith: (otherRunId: string) => Promise<void>
  clearComparison: () => void

  createRun: (payload: EvalCreatePayload) => Promise<EvalRunSummary | null>
  startRun: (runId: string) => Promise<EvalRunSummary | null>
  cancelRun: (runId: string) => Promise<void>
  reviewError: (
    runId: string,
    payload: { model_id: string; error_id: string; labels: string[]; note?: string }
  ) => Promise<boolean>
  exportHardCases: (runId: string, format: 'json' | 'csv') => Promise<string | null>
  openFolder: (runId: string) => Promise<void>
  reset: () => void
}

const DETAIL_POLL_MS = 1500
const LOG_POLL_MS = 2000
const LOG_TAIL_LIMIT = 400

export const useEvaluationStore = create<EvaluationState>((set, get) => ({
  capabilities: null,
  datasets: [],
  models: [],
  modelsLoading: false,

  runs: [],
  runsLoading: false,
  error: null,
  busy: '',

  selectedRunId: null,
  detail: null,
  logs: null,
  logOffset: 0,
  progress: null,

  metrics: null,
  images: [],
  errors: [],
  artifacts: [],
  comparison: null,

  _runPoll: null,
  _logPoll: null,

  loadCapabilities: async () => {
    try {
      const capabilities = await api.evaluationCapabilities()
      set({ capabilities })
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  loadDatasets: async () => {
    try {
      const datasets = await api.evaluationDatasets()
      set({ datasets })
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  loadModels: async (datasetId = '', versionLabel = '') => {
    set({ modelsLoading: true })
    try {
      const models = await api.evaluationModels(datasetId, versionLabel)
      set({ models, modelsLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, modelsLoading: false })
    }
  },

  loadRuns: async () => {
    set({ runsLoading: true })
    try {
      const runs = await api.listEvaluationRuns()
      set({ runs, runsLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, runsLoading: false })
    }
  },

  loadAll: async () => {
    await Promise.all([
      get().loadCapabilities(),
      get().loadDatasets(),
      get().loadModels(),
      get().loadRuns(),
    ])
  },

  selectRun: async (runId) => {
    get().stopRunPolling()
    get().stopLogPolling()
    set({
      selectedRunId: runId,
      detail: null,
      logs: null,
      logOffset: 0,
      progress: null,
      metrics: null,
      images: [],
      errors: [],
      artifacts: [],
      comparison: null,
    })
    if (!runId) return
    await get().refreshDetail()
    const detail = get().detail
    if (detail && isEvaluationActive(detail.status)) {
      get().startRunPolling(runId)
      get().startLogPolling(runId)
    } else if (detail && detail.status === 'completed') {
      await get().loadResults(runId)
    }
  },

  refreshDetail: async () => {
    const runId = get().selectedRunId
    if (!runId) return
    try {
      const detail = await api.getEvaluationRun(runId)
      set({ detail })
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  startRunPolling: (runId) => {
    get().stopRunPolling()
    const timer = window.setInterval(async () => {
      try {
        const detail = await api.getEvaluationRun(runId)
        set({ detail })
        const progress = await api.evaluationProgress(runId).catch(() => null)
        if (progress) set({ progress })
        if (!isEvaluationActive(detail.status)) {
          get().stopRunPolling()
          void get().loadRuns()
          if (detail.status === 'completed') void get().loadResults(runId)
        }
      } catch {
        get().stopRunPolling()
      }
    }, DETAIL_POLL_MS)
    set({ _runPoll: timer })
  },

  stopRunPolling: () => {
    const timer = get()._runPoll
    if (timer !== null) {
      window.clearInterval(timer)
      set({ _runPoll: null })
    }
  },

  fetchLogs: async (reset = false) => {
    const runId = get().selectedRunId
    if (!runId) return
    const offset = reset ? 0 : get().logOffset
    try {
      const logs = await api.evaluationLogs(runId, offset, LOG_TAIL_LIMIT)
      set({
        logs: reset
          ? logs
          : { ...logs, lines: [...(get().logs?.lines ?? []), ...logs.lines] },
        logOffset: logs.next_offset,
      })
    } catch {
      /* polling may race a finished run; keep last logs */
    }
  },

  startLogPolling: (runId) => {
    get().stopLogPolling()
    const timer = window.setInterval(async () => {
      if (runId !== get().selectedRunId) {
        get().stopLogPolling()
        return
      }
      const detail = get().detail
      if (detail && !isEvaluationActive(detail.status)) {
        await get().fetchLogs()
        get().stopLogPolling()
        return
      }
      await get().fetchLogs()
    }, LOG_POLL_MS)
    set({ _logPoll: timer })
  },

  stopLogPolling: () => {
    const timer = get()._logPoll
    if (timer !== null) {
      window.clearInterval(timer)
      set({ _logPoll: null })
    }
  },

  loadResults: async (runId) => {
    try {
      const [metrics, images, errors, artifacts] = await Promise.all([
        api.evaluationMetrics(runId),
        api.evaluationImages(runId),
        api.evaluationErrors(runId),
        api.evaluationArtifacts(runId),
      ])
      set({ metrics, images, errors, artifacts })
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  compareWith: async (otherRunId) => {
    const runId = get().selectedRunId
    if (!runId) return
    set({ busy: 'compare', error: null })
    try {
      const comparison = await api.compareEvaluationRuns(runId, otherRunId)
      set({ comparison, busy: '' })
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
    }
  },

  clearComparison: () => set({ comparison: null }),

  createRun: async (payload) => {
    set({ busy: 'create', error: null })
    try {
      const run = await api.createEvaluationRun(payload)
      set({ busy: '' })
      await get().loadRuns()
      await get().selectRun(run.run_id)
      return run
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  startRun: async (runId) => {
    set({ busy: 'start', error: null })
    try {
      const run = await api.startEvaluationRun(runId)
      set({ busy: '' })
      await get().loadRuns()
      if (runId === get().selectedRunId) {
        get().startRunPolling(runId)
        get().startLogPolling(runId)
      }
      return run
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  cancelRun: async (runId) => {
    set({ busy: 'cancel', error: null })
    try {
      await api.cancelEvaluationRun(runId)
      set({ busy: '' })
      await get().refreshDetail()
      await get().loadRuns()
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
    }
  },

  reviewError: async (runId, payload) => {
    set({ busy: 'review', error: null })
    try {
      await api.reviewEvaluationError(runId, payload)
      set({ busy: '' })
      const errors = await api.evaluationErrors(runId)
      set({ errors })
      return true
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return false
    }
  },

  exportHardCases: async (runId, format) => {
    set({ busy: 'export', error: null })
    try {
      const res = await api.exportEvaluationHardCases(runId, format)
      set({ busy: '' })
      return res.path
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  openFolder: async (runId) => {
    try {
      await api.openEvaluationRunFolder(runId)
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  reset: () => {
    get().stopRunPolling()
    get().stopLogPolling()
    set({
      detail: null,
      logs: null,
      selectedRunId: null,
      progress: null,
      metrics: null,
      images: [],
      errors: [],
      artifacts: [],
      comparison: null,
      error: null,
    })
  },
}))