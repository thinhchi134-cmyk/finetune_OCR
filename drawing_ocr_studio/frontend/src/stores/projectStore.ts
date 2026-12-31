import { create } from 'zustand'
import { api } from '../services/api'
import type { Project } from '../types'

interface ProjectState {
  projects: Project[]
  loading: boolean
  error: string | null
  load: (includeArchived?: boolean) => Promise<void>
  create: (name: string, description?: string) => Promise<Project>
  rename: (id: string, name: string) => Promise<void>
  setArchived: (id: string, archived: boolean) => Promise<void>
}

export const useProjectStore = create<ProjectState>((set, get) => ({
  projects: [],
  loading: false,
  error: null,
  load: async (includeArchived = false) => {
    set({ loading: true, error: null })
    try {
      const projects = await api.listProjects(includeArchived)
      set({ projects, loading: false })
    } catch (e) {
      set({ error: (e as Error).message, loading: false })
    }
  },
  create: async (name, description = '') => {
    const project = await api.createProject(name, description)
    set({ projects: [project, ...get().projects] })
    return project
  },
  rename: async (id, name) => {
    const updated = await api.updateProject(id, { name })
    set({ projects: get().projects.map((p) => (p.id === id ? updated : p)) })
  },
  setArchived: async (id, archived) => {
    const updated = await api.updateProject(id, { archived })
    set({
      projects: get().projects.filter((p) => !(p.id === id && archived)).map((p) =>
        p.id === id ? updated : p
      ),
    })
  },
}))