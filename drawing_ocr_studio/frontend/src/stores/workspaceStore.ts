import { create } from 'zustand'
import { api } from '../services/api'
import type { ImageMeta, Project } from '../types'

export interface ImageFilters {
  search: string
  category: string
  split: string
  status: string
}

interface WorkspaceState {
  project: Project | null
  images: ImageMeta[]
  selectedImageId: string | null
  filters: ImageFilters
  loading: boolean
  error: string | null
  loadProject: (projectId: string) => Promise<void>
  loadImages: () => Promise<void>
  selectImage: (imageId: string | null) => void
  setFilter: (patch: Partial<ImageFilters>) => void
  upload: (files: File[], category?: string) => Promise<void>
  updateImage: (imageId: string, patch: { category?: string; split?: string }) => Promise<void>
  selectedImage: () => ImageMeta | null
}

export const useWorkspaceStore = create<WorkspaceState>((set, get) => ({
  project: null,
  images: [],
  selectedImageId: null,
  filters: { search: '', category: '', split: '', status: '' },
  loading: false,
  error: null,

  loadProject: async (projectId) => {
    set({ loading: true, error: null })
    try {
      const projects = await api.listProjects(true)
      const project = projects.find((p) => p.id === projectId) ?? null
      set({ project, loading: false })
      await get().loadImages()
    } catch (e) {
      set({ error: (e as Error).message, loading: false })
    }
  },

  loadImages: async () => {
    const { project, filters } = get()
    if (!project) return
    set({ loading: true })
    try {
      const params: Record<string, string> = {}
      if (filters.search) params.search = filters.search
      if (filters.category) params.category = filters.category
      if (filters.split) params.split = filters.split
      if (filters.status) params.status = filters.status
      const images = await api.listImages(project.id, params)
      set({ images, loading: false })
    } catch (e) {
      set({ error: (e as Error).message, loading: false })
    }
  },

  selectImage: (imageId) => set({ selectedImageId: imageId }),

  setFilter: (patch) => {
    set({ filters: { ...get().filters, ...patch } })
    void get().loadImages()
  },

  upload: async (files, category = '') => {
    const { project } = get()
    if (!project || files.length === 0) return
    await api.uploadImages(project.id, files, category)
    await get().loadImages()
  },

  updateImage: async (imageId, patch) => {
    const updated = await api.updateImage(imageId, patch)
    set({
      images: get().images.map((im) => (im.id === imageId ? updated : im)),
    })
  },

  selectedImage: () => {
    const { images, selectedImageId } = get()
    return images.find((im) => im.id === selectedImageId) ?? null
  },
}))