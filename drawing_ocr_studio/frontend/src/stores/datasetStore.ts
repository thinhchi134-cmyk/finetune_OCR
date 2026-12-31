import { create } from 'zustand'
import { api } from '../services/api'
import type {
  DatasetInfo,
  DatasetJobInfo,
  DatasetSummary,
  DictionaryCompatibility,
  ExportConfig,
  SplitPlan,
  ValidationResult,
} from '../types'
import { isDatasetJobActive } from '../types'

interface DatasetState {
  datasets: DatasetInfo[]
  loading: boolean
  error: string | null

  // per-project readiness
  summary: DatasetSummary | null
  summaryProjectId: string | null
  summaryLoading: boolean

  // validation / split preview
  validation: ValidationResult | null
  validationLoading: boolean
  splitPlan: SplitPlan | null
  splitLoading: boolean

  // compatibility
  compatibility: DictionaryCompatibility | null
  compatibilityLoading: boolean

  // export job
  job: DatasetJobInfo | null
  jobBusy: boolean
  _pollTimer: number | null

  loadDatasets: () => Promise<void>
  loadSummary: (projectId: string) => Promise<void>
  validate: (cfg: Partial<ExportConfig>) => Promise<ValidationResult | null>
  previewSplit: (cfg: Partial<ExportConfig>) => Promise<SplitPlan | null>
  loadCompatibility: (projectId?: string) => Promise<void>
  exportDataset: (cfg: ExportConfig) => Promise<DatasetJobInfo | null>
  startPolling: (jobId: string) => void
  cancelJob: () => Promise<void>
  stopPolling: () => void
  reset: () => void
}

const POLL_MS = 1200

export const useDatasetStore = create<DatasetState>((set, get) => ({
  datasets: [],
  loading: false,
  error: null,
  summary: null,
  summaryProjectId: null,
  summaryLoading: false,
  validation: null,
  validationLoading: false,
  splitPlan: null,
  splitLoading: false,
  compatibility: null,
  compatibilityLoading: false,
  job: null,
  jobBusy: false,
  _pollTimer: null,

  loadDatasets: async () => {
    set({ loading: true, error: null })
    try {
      const datasets = await api.listDatasets()
      set({ datasets, loading: false })
    } catch (e) {
      set({ error: (e as Error).message, loading: false })
    }
  },

  loadSummary: async (projectId: string) => {
    set({ summaryLoading: true })
    try {
      const summary = await api.datasetSummary(projectId)
      set({ summary, summaryProjectId: projectId, summaryLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, summaryLoading: false })
    }
  },

  validate: async (cfg) => {
    set({ validationLoading: true })
    try {
      const validation = await api.validateDataset(cfg)
      set({ validation, validationLoading: false })
      return validation
    } catch (e) {
      set({ error: (e as Error).message, validationLoading: false })
      return null
    }
  },

  previewSplit: async (cfg) => {
    set({ splitLoading: true })
    try {
      const splitPlan = await api.previewSplit(cfg)
      set({ splitPlan, splitLoading: false })
      return splitPlan
    } catch (e) {
      set({ error: (e as Error).message, splitLoading: false })
      return null
    }
  },

  loadCompatibility: async (projectId = '') => {
    set({ compatibilityLoading: true })
    try {
      const compatibility = await api.dictionaryCompatibility(projectId)
      set({ compatibility, compatibilityLoading: false })
    } catch (e) {
      set({ error: (e as Error).message, compatibilityLoading: false })
    }
  },

  exportDataset: async (cfg) => {
    set({ jobBusy: true, error: null })
    try {
      const res = await api.exportDataset(cfg)
      const job = await api.getDatasetJob(res.job_id)
      set({ job, jobBusy: false })
      get().startPolling(res.job_id)
      return job
    } catch (e) {
      set({ error: (e as Error).message, jobBusy: false })
      return null
    }
  },

  startPolling: (jobId: string) => {
    get().stopPolling()
    const timer = window.setInterval(async () => {
      try {
        const job = await api.getDatasetJob(jobId)
        set({ job })
        if (!isDatasetJobActive(job)) {
          get().stopPolling()
          void get().loadDatasets()
        }
      } catch {
        get().stopPolling()
      }
    }, POLL_MS)
    set({ _pollTimer: timer })
  },

  cancelJob: async () => {
    const job = get().job
    if (!job) return
    try {
      await api.cancelDatasetJob(job.id)
    } catch (e) {
      set({ error: (e as Error).message })
    }
  },

  stopPolling: () => {
    const timer = get()._pollTimer
    if (timer !== null) {
      window.clearInterval(timer)
      set({ _pollTimer: null })
    }
  },

  reset: () => {
    get().stopPolling()
    set({
      validation: null,
      splitPlan: null,
      job: null,
      error: null,
    })
  },
}))