import { create } from 'zustand'
import { api } from '../services/api'
import type {
  BaseModelInfo,
  DatasetOption,
  PreflightReport,
  TrainingCreatePayload,
  TrainingEnvironment,
  TrainingLogs,
  TrainingRunDetail,
  TrainingRunSummary,
  TrainingUiSchema,
} from '../types'
import { isTrainingActive } from '../types'

interface TrainingState {
  // reference data
  environment: TrainingEnvironment | null
  envLoading: boolean
  baseModels: BaseModelInfo[]
  modelsLoading: boolean
  datasetOptions: DatasetOption[]
  optionsLoading: boolean
  schema: TrainingUiSchema | null

  // runs
  runs: TrainingRunSummary[]
  runsLoading: boolean
  error: string | null
  busy: string

  // selected run
  selectedRunId: string | null
  detail: TrainingRunDetail | null
  logs: TrainingLogs | null
  logOffset: number
  logAutoScroll: boolean

  // preflight
  preflight: PreflightReport | null
  preflightLoading: boolean

  _runPoll: number | null
  _logPoll: number | null

  loadEnvironment: (force?: boolean) => Promise<void>
  loadBaseModels: (verify?: boolean) => Promise<void>
  loadDatasetOptions: () => Promise<void>
  loadSchema: () => Promise<void>
  loadRuns: () => Promise<void>
  loadAll: () => Promise<void>

  selectRun: (runId: string | null) => Promise<void>
  refreshDetail: () => Promise<void>
  startRunPolling: (runId: string) => void
  stopRunPolling: () => void

  fetchLogs: (reset?: boolean) => Promise<void>
  startLogPolling: (runId: string) => void
  stopLogPolling: () => void

  runPreflight: (payload: Record<string, unknown>) => Promise<PreflightReport | null>
  clearPreflight: () => void
  createSmokeRun: (overrides: Record<string, unknown>) => Promise<TrainingRunSummary | null>
  createRealRun: (payload: TrainingCreatePayload) => Promise<TrainingRunSummary | null>
  startRun: (runId: string) => Promise<TrainingRunSummary | null>
  stopRun: (runId: string) => Promise<void>
  resumeRun: (runId: string) => Promise<TrainingRunSummary | null>
  exportInference: (
    runId: string,
    payload?: { checkpoint?: string; fixture_image_ids?: string[] }
  ) => Promise<boolean>
  openFolder: (runId: string) => Promise<void>
  reset: () => void
}

const DETAIL_POLL_MS = 1500
const LOG_POLL_MS = 2000
const LOG_TAIL_LIMIT = 400

export const useTrainingStore = create<TrainingState>((set, get) => ({
  environment: null,
  envLoading: false,
  baseModels: [],
  modelsLoading: false,
  datasetOptions: [],
  optionsLoading: false,
  schema: null,

  runs: [],
  runsLoading: false,
  error: null,
  busy: '',

  selectedRunId: null,
  detail: null,
  logs: null,
  logOffset: 0,
  logAutoScroll: true,

  preflight: null,
  preflightLoading: false,

  _runPoll: null,
  _logPoll: null,

  loadEnvironment: async (force = false) => {
    set({ envLoading: true })
    try {
      const environment = await api.trainingEnvironment(force)
      set({ environment, envLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, envLoading: false })
    }
  },

  loadBaseModels: async (verify = false) => {
    set({ modelsLoading: true })
    try {
      const baseModels = await api.trainingBaseModels(verify)
      set({ baseModels, modelsLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, modelsLoading: false })
    }
  },

  loadDatasetOptions: async () => {
    set({ optionsLoading: true })
    try {
      const datasetOptions = await api.trainingDatasetOptions()
      set({ datasetOptions, optionsLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, optionsLoading: false })
    }
  },

  loadSchema: async () => {
    try {
      const schema = await api.trainingPresets()
      set({ schema })
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  loadRuns: async () => {
    set({ runsLoading: true })
    try {
      const runs = await api.listTrainingRuns()
      set({ runs, runsLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, runsLoading: false })
    }
  },

  loadAll: async () => {
    await Promise.all([
      get().loadEnvironment(false),
      get().loadBaseModels(false),
      get().loadDatasetOptions(),
      get().loadSchema(),
      get().loadRuns(),
    ])
  },

  selectRun: async (runId) => {
    get().stopRunPolling()
    get().stopLogPolling()
    set({ selectedRunId: runId, detail: null, logs: null, logOffset: 0 })
    if (!runId) return
    await get().refreshDetail()
    await get().fetchLogs(true)
    const detail = get().detail
    if (detail && isTrainingActive(detail.status)) {
      get().startRunPolling(runId)
      get().startLogPolling(runId)
    }
  },

  refreshDetail: async () => {
    const runId = get().selectedRunId
    if (!runId) return
    try {
      const detail = await api.getTrainingRun(runId)
      set({ detail })
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  startRunPolling: (runId) => {
    get().stopRunPolling()
    const timer = window.setInterval(async () => {
      try {
        const detail = await api.getTrainingRun(runId)
        set({ detail })
        if (!isTrainingActive(detail.status)) {
          get().stopRunPolling()
          void get().loadRuns()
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
      const logs = await api.trainingLogs(runId, offset, LOG_TAIL_LIMIT)
      set({
        logs: reset
          ? logs
          : {
              ...logs,
              lines: [...(get().logs?.lines ?? []), ...logs.lines],
            },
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
      if (detail && !isTrainingActive(detail.status)) {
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

  runPreflight: async (payload) => {
    set({ preflightLoading: true })
    try {
      const preflight = await api.trainingPreflight(payload)
      set({ preflight, preflightLoading: false })
      return preflight
    } catch (e) {
      set({ error: (e as Error).message, preflightLoading: false })
      return null
    }
  },

  clearPreflight: () => set({ preflight: null }),

  createSmokeRun: async (overrides) => {
    set({ busy: 'smoke', error: null })
    try {
      const run = await api.createSmokeRun(overrides, true)
      set({ busy: '' })
      await get().loadRuns()
      await get().selectRun(run.run_id)
      return run
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  createRealRun: async (payload) => {
    set({ busy: 'create', error: null })
    try {
      const res = await api.createTrainingRun(payload)
      set({ busy: '' })
      await get().loadRuns()
      // task='both' → {runs: [det, rec]}; select the first (det) run
      const first = 'runs' in res ? res.runs[0] : res
      if (first) await get().selectRun(first.run_id)
      return first
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  startRun: async (runId) => {
    set({ busy: 'start', error: null })
    try {
      const run = await api.startTrainingRun(runId)
      set({ busy: '' })
      await get().loadRuns()
      return run
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  stopRun: async (runId) => {
    set({ busy: 'stop', error: null })
    try {
      await api.stopTrainingRun(runId)
      set({ busy: '' })
      await get().refreshDetail()
      await get().loadRuns()
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
    }
  },

  resumeRun: async (runId) => {
    set({ busy: 'resume', error: null })
    try {
      const run = await api.resumeTrainingRun(runId)
      set({ busy: '' })
      await get().loadRuns()
      await get().selectRun(run.run_id)
      return run
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return null
    }
  },

  exportInference: async (runId, payload = {}) => {
    set({ busy: 'export', error: null })
    try {
      await api.exportTrainingInference(runId, payload)
      set({ busy: '' })
      await get().refreshDetail()
      return true
    } catch (e) {
      set({ error: (e as Error).message, busy: '' })
      return false
    }
  },

  openFolder: async (runId) => {
    try {
      await api.openTrainingRunFolder(runId)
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
      preflight: null,
      error: null,
    })
  },
}))