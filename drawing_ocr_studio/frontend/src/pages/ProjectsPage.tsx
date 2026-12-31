import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useProjectStore } from '../stores/projectStore'

export function ProjectsPage() {
  const navigate = useNavigate()
  const { projects, loading, error, load, create, rename, setArchived } = useProjectStore()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [showArchived, setShowArchived] = useState(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    void load(showArchived)
  }, [showArchived, load])

  const onCreate = async () => {
    if (!name.trim()) return
    setBusy(true)
    try {
      const project = await create(name.trim(), description.trim())
      setName('')
      setDescription('')
      navigate(`/projects/${project.id}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="projects-page">
      <header className="app-header">
        <h1>Drawing OCR Training Studio</h1>
        <span className="muted">Phase 01–05 · annotation + OCR review + dataset export + fine-tuning</span>
        <div className="header-spacer" />
        <button className="btn" onClick={() => navigate('/datasets')}>
          Dataset Builder
        </button>{' '}
        <button className="btn" onClick={() => navigate('/training')}>
          Training
        </button>
      </header>

      <section className="panel create-panel">
        <h2>New project</h2>
        <div className="create-row">
          <input
            className="text-input"
            placeholder="Project name (e.g. Pile layout drawings Q4-2026)"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void onCreate()}
          />
          <input
            className="text-input"
            placeholder="Description (optional)"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void onCreate()}
          />
          <button className="btn primary" onClick={() => void onCreate()} disabled={busy || !name.trim()}>
            Create project
          </button>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2>Projects</h2>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={showArchived}
              onChange={(e) => setShowArchived(e.target.checked)}
            />
            Show archived
          </label>
        </div>
        {error && <div className="error-banner">{error}</div>}
        {loading && projects.length === 0 && <div className="muted">Loading…</div>}
        {!loading && projects.length === 0 && (
          <div className="muted empty-hint">No projects yet. Create one above.</div>
        )}
        <table className="project-table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Description</th>
              <th>Drawings</th>
              <th>Annotated</th>
              <th>Created</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {projects.map((p) => (
              <tr key={p.id} className={p.archived ? 'archived-row' : ''}>
                <td>
                  <button className="link-btn" onClick={() => navigate(`/projects/${p.id}`)}>
                    {p.name}
                  </button>
                  {p.archived && <span className="chip">archived</span>}
                </td>
                <td className="muted">{p.description || '—'}</td>
                <td>{p.image_count}</td>
                <td>{p.annotated_image_count}</td>
                <td className="muted">{new Date(p.created_at).toLocaleDateString()}</td>
                <td className="actions-cell">
                  <button className="btn" onClick={() => navigate(`/projects/${p.id}`)}>
                    Open
                  </button>
                  <button
                    className="btn"
                    onClick={() => {
                      const next = window.prompt('Rename project', p.name)
                      if (next !== null && next.trim()) void rename(p.id, next.trim())
                    }}
                  >
                    Rename
                  </button>
                  <button
                    className="btn"
                    onClick={() => void setArchived(p.id, !p.archived)}
                  >
                    {p.archived ? 'Unarchive' : 'Archive'}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  )
}