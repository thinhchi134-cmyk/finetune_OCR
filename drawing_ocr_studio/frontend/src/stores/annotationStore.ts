import { create } from 'zustand'
import { api } from '../services/api'
import type { Annotation, Pt, SaveState, Tool } from '../types'

let localCounter = 0

interface AnnotationState {
  imageId: string | null
  annotations: Annotation[]
  selectedId: string | null
  tool: Tool
  showLabels: boolean
  showAnnotations: boolean
  saveState: SaveState
  saveError: string | null
  loading: boolean

  undoStack: Annotation[][]
  redoStack: Annotation[][]
  dirtyIds: Set<string>
  deletedIds: Set<string>
  /** Local id -> server id for annotations created by the last flush. */
  flushIdMap: Record<string, string>

  load: (imageId: string) => Promise<void>
  reset: () => void
  setTool: (tool: Tool) => void
  toggleLabels: () => void
  toggleVisibility: () => void
  select: (id: string | null) => void
  selectRelative: (delta: number) => void
  /** Replace one local annotation with the authoritative server version. */
  applyServerAnnotation: (server: Annotation) => void

  addAnnotation: (polygon: Pt[]) => string
  updateAnnotation: (id: string, patch: Partial<Annotation>, history?: boolean) => void
  deleteAnnotation: (id: string) => void
  pushHistory: () => void

  undo: () => void
  redo: () => void

  flush: () => Promise<void>
  markDirty: () => void
}

const clone = <T,>(v: T): T => structuredClone(v)

export const useAnnotationStore = create<AnnotationState>((set, get) => {
  const pushHistory = () => {
    const { annotations, undoStack } = get()
    set({
      undoStack: [...undoStack.slice(-49), clone(annotations)],
      redoStack: [],
    })
  }

  const markLocalDirty = (id: string) => {
    const dirtyIds = new Set(get().dirtyIds)
    dirtyIds.add(id)
    set({ dirtyIds, saveState: 'dirty' })
  }

  return {
    imageId: null,
    annotations: [],
    selectedId: null,
    tool: 'select',
    showLabels: true,
    showAnnotations: true,
    saveState: 'saved',
    saveError: null,
    loading: false,

    undoStack: [],
    redoStack: [],
    dirtyIds: new Set(),
    deletedIds: new Set(),
    flushIdMap: {},

    load: async (imageId) => {
      set({ loading: true, saveError: null })
      try {
        // Flush any pending changes for the previous image first.
        await get().flush()
        const doc = await api.getAnnotations(imageId)
        set({
          imageId,
          annotations: doc.annotations.map((a) => ({ ...a })),
          selectedId: null,
          undoStack: [],
          redoStack: [],
          dirtyIds: new Set(),
          deletedIds: new Set(),
          flushIdMap: {},
          saveState: 'saved',
          loading: false,
        })
      } catch (e) {
        set({ loading: false, saveState: 'error', saveError: (e as Error).message })
      }
    },

    reset: () =>
      set({
        imageId: null,
        annotations: [],
        selectedId: null,
        undoStack: [],
        redoStack: [],
        dirtyIds: new Set(),
        deletedIds: new Set(),
        flushIdMap: {},
        saveState: 'saved',
      }),

    setTool: (tool) => set({ tool }),
    toggleLabels: () => set({ showLabels: !get().showLabels }),
    toggleVisibility: () => set({ showAnnotations: !get().showAnnotations }),

    select: (id) => set({ selectedId: id }),

    selectRelative: (delta) => {
      const { annotations, selectedId } = get()
      if (annotations.length === 0) return
      const idx = annotations.findIndex((a) => a.annotation_id === selectedId)
      const next =
        idx === -1
          ? delta > 0
            ? 0
            : annotations.length - 1
          : (idx + delta + annotations.length) % annotations.length
      set({ selectedId: annotations[next].annotation_id })
    },

    addAnnotation: (polygon) => {
      pushHistory()
      const id = `local-${++localCounter}-${Date.now()}`
      const ann: Annotation = {
        id: '',
        annotation_id: id,
        polygon,
        transcription: '',
        orientation: 0,
        ignore: false,
        status: 'reviewed',
        source: 'human',
        ocr_hypotheses: [],
        // Phase 03: a manual polygon is human-confirmed geometry; it carries
        // no transcription yet (the backend derives the same defaults).
        suggested_transcription: '',
        geometry_status: 'reviewed',
        transcription_status: 'missing',
        text_presence: 'unknown',
        provenance: {},
        created_at: null,
        updated_at: null,
        _new: true,
      }
      set({ annotations: [...get().annotations, ann], selectedId: id })
      markLocalDirty(id)
      return id
    },

    applyServerAnnotation: (server) => {
      const annotations = get().annotations.map((a) =>
        a.annotation_id === server.annotation_id
          ? { ...server, _new: false }
          : a
      )
      const dirtyIds = new Set(get().dirtyIds)
      dirtyIds.delete(server.annotation_id)
      // A server-synced annotation is no longer local-only: selection may
      // still point at it under either id, keep whichever matches.
      set({
        annotations,
        dirtyIds,
        saveState: dirtyIds.size === 0 ? 'saved' : get().saveState,
      })
    },

    updateAnnotation: (id, patch, history = false) => {
      if (history) pushHistory()
      const annotations = get().annotations.map((a) =>
        a.annotation_id === id ? { ...a, ...patch } : a
      )
      set({ annotations })
      markLocalDirty(id)
    },

    deleteAnnotation: (id) => {
      const ann = get().annotations.find((a) => a.annotation_id === id)
      if (!ann) return
      pushHistory()
      const deletedIds = new Set(get().deletedIds)
      if (ann._new) {
        // Never persisted: just drop it locally.
        deletedIds.delete(id)
      } else {
        // Persisted annotations are deleted by INTERNAL id: ann_code can be
        // duplicated across projects and would 409 (or worse, hit the wrong
        // row) if sent as the reference.
        deletedIds.add(ann.id || id)
      }
      set({
        annotations: get().annotations.filter((a) => a.annotation_id !== id),
        selectedId: null,
        deletedIds,
      })
      markLocalDirty('__deleted__')
    },

    undo: () => {
      const { undoStack, annotations, redoStack } = get()
      if (undoStack.length === 0) return
      const prev = undoStack[undoStack.length - 1]
      set({
        annotations: prev,
        undoStack: undoStack.slice(0, -1),
        redoStack: [...redoStack, clone(annotations)],
        saveState: 'dirty',
      })
    },

    redo: () => {
      const { redoStack, annotations, undoStack } = get()
      if (redoStack.length === 0) return
      const next = redoStack[redoStack.length - 1]
      set({
        annotations: next,
        redoStack: redoStack.slice(0, -1),
        undoStack: [...undoStack, clone(annotations)],
        saveState: 'dirty',
      })
    },

    markDirty: () => set({ saveState: 'dirty' }),

    pushHistory,

    flush: async () => {
      const { annotations, dirtyIds, deletedIds, imageId } = get()
      if (!imageId) return
      // Clear stale mappings first: callers resolve ids right after flush.
      set({ flushIdMap: {} })
      if (dirtyIds.size === 0 && deletedIds.size === 0) return
      set({ saveState: 'saving', saveError: null })
      const idMap: Record<string, string> = {}
      try {
        // Deletions first.
        for (const id of deletedIds) {
          if (!id.startsWith('local-')) {
            await api.deleteAnnotation(id)
          }
        }
        // Creates and updates.
        for (const ann of annotations) {
          if (!dirtyIds.has(ann.annotation_id)) continue
          const payload = {
            polygon: ann.polygon,
            transcription: ann.transcription,
            orientation: ann.orientation,
            ignore: ann.ignore,
            status: ann.status,
            source: ann.source,
            ocr_hypotheses: ann.ocr_hypotheses,
          }
          if (ann._new) {
            const created = await api.createAnnotation(imageId, payload)
            const createdId = created.annotation_id
            idMap[ann.annotation_id] = createdId
            set({
              annotations: get().annotations.map((a) =>
                a.annotation_id === ann.annotation_id
                  ? { ...created, _new: false }
                  : a
              ),
              // Keep the selection attached to the annotation after its
              // local id is replaced by the server-assigned code.
              selectedId:
                get().selectedId === ann.annotation_id ? createdId : get().selectedId,
              dirtyIds: (() => {
                const s = new Set(get().dirtyIds)
                s.delete(ann.annotation_id)
                return s
              })(),
            })
          } else {
            await api.updateAnnotation(ann.id || ann.annotation_id, payload)
            set({
              dirtyIds: (() => {
                const s = new Set(get().dirtyIds)
                s.delete(ann.annotation_id)
                return s
              })(),
            })
          }
        }
        set({
          saveState: 'saved',
          dirtyIds: new Set(),
          deletedIds: new Set(),
          flushIdMap: idMap,
        })
      } catch (e) {
        set({ saveState: 'error', saveError: (e as Error).message })
      }
    },
  }
})