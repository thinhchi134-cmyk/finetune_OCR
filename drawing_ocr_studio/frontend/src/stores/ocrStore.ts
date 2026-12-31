import { create } from 'zustand'
import { api } from '../services/api'
import { useAnnotationStore } from './annotationStore'
import { isJobActive } from '../types'
import type {
  Annotation,
  OcrCapabilities,
  OcrClearResult,
  OcrJob,
  OcrMode,
  ReviewSummary,
} from '../types'

const TERMINAL_JOB_STATES = ['completed', 'cancelled', 'failed']

let pollTimer: ReturnType<typeof setInterval> | null = null

function stopPolling() {
  if (pollTimer !== null) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

export interface AutoAnnotatePayload {
  mode: OcrMode
  resolution_mode?: 'fixed' | 'native' | 'roi' | null
  limit_side_len?: number | null
  rois?: { name?: string; bbox: [number, number, number, number] }[] | null
  det_model?: string | null
}

export interface ReviewActionPayload {
  action:
    | 'accept_geometry'
    | 'reject_geometry'
    | 'accept_transcription'
    | 'set_transcription'
    | 'mark_unreadable'
    | 'mark_ambiguous'
    | 'set_presence'
    | 'ignore'
    | 'restore'
  text_presence?: 'unknown' | 'text' | 'non_text' | 'ambiguous' | null
  transcription?: string | null
}

interface OcrState {
  capabilities: OcrCapabilities | null
  capsLoading: boolean
  capsError: string | null

  job: OcrJob | null
  jobImageId: string | null
  jobError: string | null

  summary: ReviewSummary | null
  summaryLoading: boolean
  busy: boolean
  busyError: string | null

  loadCapabilities: () => Promise<void>
  /** Resume polling if the image already has an active job (page reload). */
  resumeIfActive: (imageId: string) => Promise<void>
  startJob: (imageId: string, payload: AutoAnnotatePayload) => Promise<void>
  cancelJob: () => Promise<void>
  loadSummary: (imageId: string | null) => Promise<void>
  completeReview: (
    imageId: string,
    confirmGeometry: boolean,
    confirmTranscription: boolean
  ) => Promise<void>
  reviewAction: (
    annotationId: string,
    payload: ReviewActionPayload
  ) => Promise<Annotation | null>
  recognizeOne: (annotationId: string, mode?: OcrMode) => Promise<Annotation | null>
  /** Delete Auto-OCR proposals on one image (protected rows kept unless
   *  includeReviewed). Returns null on error. */
  clearOcrResults: (
    imageId: string,
    includeReviewed: boolean
  ) => Promise<OcrClearResult | null>
}

export const useOcrStore = create<OcrState>((set, get) => {
  /** Refresh annotations + summary after a job reaches a terminal state. */
  const refreshAfterJob = async (imageId: string) => {
    // Only reload the annotation store when the user is still on that
    // image — switching drawings mid-job must not yank the view back.
    const annStore = useAnnotationStore.getState()
    if (annStore.imageId === imageId) {
      try {
        await annStore.load(imageId)
      } catch {
        /* load() records its own error state */
      }
    }
    await get().loadSummary(imageId)
  }

  const poll = (imageId: string) => {
    stopPolling()
    pollTimer = setInterval(async () => {
      const current = get().job
      if (!current || !isJobActive(current)) return
      try {
        const job = await api.getJob(current.id)
        set({ job })
        if (!isJobActive(job) || TERMINAL_JOB_STATES.includes(job.status)) {
          stopPolling()
          await refreshAfterJob(imageId)
        }
      } catch (e) {
        // A transient fetch failure must not kill the poll loop; the job
        // state stays on screen and the next tick retries.
        set({ jobError: (e as Error).message })
      }
    }, 1000)
  }

  return {
    capabilities: null,
    capsLoading: false,
    capsError: null,

    job: null,
    jobImageId: null,
    jobError: null,

    summary: null,
    summaryLoading: false,
    busy: false,
    busyError: null,

    loadCapabilities: async () => {
      set({ capsLoading: true, capsError: null })
      try {
        const capabilities = await api.ocrCapabilities()
        set({ capabilities, capsLoading: false })
      } catch (e) {
        set({ capsLoading: false, capsError: (e as Error).message })
      }
    },

    resumeIfActive: async (imageId) => {
      try {
        const jobs = await api.listImageJobs(imageId)
        const active = jobs.find((j) => isJobActive(j))
        if (active) {
          set({ job: active, jobImageId: imageId, jobError: null })
          poll(imageId)
        }
      } catch {
        /* non-fatal: capabilities/errors surface elsewhere */
      }
    },

    startJob: async (imageId, payload) => {
      set({ jobError: null })
      try {
        const job = await api.autoAnnotate(imageId, payload)
        set({ job, jobImageId: imageId })
        poll(imageId)
      } catch (e) {
        set({ jobError: (e as Error).message })
      }
    },

    cancelJob: async () => {
      const job = get().job
      if (!job) return
      set({ jobError: null })
      try {
        await api.cancelJob(job.id)
        set({ job: { ...job, cancel_requested: true } })
        // The worker confirms cancellation on its next checkpoint; polling
        // picks up the terminal state and refreshes the view.
      } catch (e) {
        set({ jobError: (e as Error).message })
      }
    },

    loadSummary: async (imageId) => {
      if (!imageId) {
        set({ summary: null })
        return
      }
      set({ summaryLoading: true })
      try {
        const summary = await api.reviewSummary(imageId)
        set({ summary, summaryLoading: false })
      } catch {
        set({ summary: null, summaryLoading: false })
      }
    },

    completeReview: async (imageId, confirmGeometry, confirmTranscription) => {
      set({ busy: true, busyError: null })
      try {
        const summary = await api.completeReview(imageId, {
          confirm_geometry: confirmGeometry,
          confirm_transcription: confirmTranscription,
        })
        set({ summary, busy: false })
      } catch (e) {
        set({ busy: false, busyError: (e as Error).message })
      }
    },

    reviewAction: async (annotationId, payload) => {
      set({ busy: true, busyError: null })
      try {
        // Persist any local edits first so the review applies to the
        // server-side copy and the returned record replaces the local one.
        await useAnnotationStore.getState().flush()
        const st = useAnnotationStore.getState()
        const targetId = st.flushIdMap[annotationId] ?? annotationId
        const updated = await api.reviewAnnotation(targetId, payload)
        useAnnotationStore.getState().applyServerAnnotation(updated)
        const imageId = get().jobImageId ?? useAnnotationStore.getState().imageId
        if (imageId) await get().loadSummary(imageId)
        set({ busy: false })
        return updated
      } catch (e) {
        set({ busy: false, busyError: (e as Error).message })
        return null
      }
    },

    recognizeOne: async (annotationId, mode = 'det_paddle') => {
      set({ busy: true, busyError: null })
      try {
        await useAnnotationStore.getState().flush()
        const st = useAnnotationStore.getState()
        const targetId = st.flushIdMap[annotationId] ?? annotationId
        const updated = await api.recognizeAnnotation(targetId, mode)
        useAnnotationStore.getState().applyServerAnnotation(updated)
        const imageId = get().jobImageId ?? useAnnotationStore.getState().imageId
        if (imageId) await get().loadSummary(imageId)
        set({ busy: false })
        return updated
      } catch (e) {
        set({ busy: false, busyError: (e as Error).message })
        return null
      }
    },

    clearOcrResults: async (imageId, includeReviewed) => {
      set({ busy: true, busyError: null })
      try {
        // Persist local drafts first: unflushed human drawings must not be
        // lost, and the server-side copy is what gets deleted.
        await useAnnotationStore.getState().flush()
        const result = await api.clearOcrAnnotations(imageId, { includeReviewed })
        const annStore = useAnnotationStore.getState()
        if (annStore.imageId === imageId) {
          try {
            await annStore.load(imageId)
          } catch {
            /* load() records its own error state */
          }
        }
        await get().loadSummary(imageId)
        set({ busy: false })
        return result
      } catch (e) {
        set({ busy: false, busyError: (e as Error).message })
        return null
      }
    },
  }
})