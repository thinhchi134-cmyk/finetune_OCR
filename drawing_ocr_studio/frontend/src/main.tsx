import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { useAnnotationStore } from './stores/annotationStore'
import { useDatasetStore } from './stores/datasetStore'
import { useOcrStore } from './stores/ocrStore'
import { useProjectStore } from './stores/projectStore'
import { useWorkspaceStore } from './stores/workspaceStore'
import './index.css'

// Dev aid: expose stores for debugging and automated UI checks.
;(window as unknown as Record<string, unknown>).__studioStores = {
  annotation: useAnnotationStore,
  dataset: useDatasetStore,
  ocr: useOcrStore,
  project: useProjectStore,
  workspace: useWorkspaceStore,
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
)