import { create } from 'zustand'
import type { Pt } from '../types'

interface UiState {
  cursor: Pt | null
  zoom: number
  setCursor: (p: Pt | null) => void
  setZoom: (z: number) => void
}

/** Small high-frequency UI state, isolated so only the status bar re-renders. */
export const useUiStore = create<UiState>((set) => ({
  cursor: null,
  zoom: 1,
  setCursor: (cursor) => set({ cursor }),
  setZoom: (zoom) => set({ zoom }),
}))