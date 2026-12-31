import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { DatasetBuilderPage } from './pages/DatasetBuilderPage'
import { EvaluationPage } from './pages/EvaluationPage'
import { ProjectsPage } from './pages/ProjectsPage'
import { TrainingPage } from './pages/TrainingPage'
import { WorkspacePage } from './pages/WorkspacePage'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<ProjectsPage />} />
        <Route path="/projects/:projectId" element={<WorkspacePage />} />
        <Route path="/datasets" element={<DatasetBuilderPage />} />
        <Route path="/training" element={<TrainingPage />} />
        <Route path="/evaluation" element={<EvaluationPage />} />
      </Routes>
    </BrowserRouter>
  )
}