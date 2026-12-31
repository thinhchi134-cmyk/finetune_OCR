import { useRef, useState } from 'react'
import { useWorkspaceStore } from '../stores/workspaceStore'
import { useAnnotationStore } from '../stores/annotationStore'
import type { ImageMeta } from '../types'

const STATUS_LABEL: Record<string, string> = {
  not_annotated: 'Not annotated',
  in_progress: 'In progress',
  complete: 'Complete',
}

const SPLIT_LABEL: Record<string, string> = {
  unassigned: 'Split…',
  train: 'Train',
  validation: 'Val',
  test: 'Test',
}

function ImageRow({ image }: { image: ImageMeta }) {
  const selectedId = useWorkspaceStore((s) => s.selectedImageId)
  const selectImage = useWorkspaceStore((s) => s.selectImage)
  const updateImage = useWorkspaceStore((s) => s.updateImage)
  const loadAnnotations = useAnnotationStore((s) => s.load)

  const open = () => {
    selectImage(image.id)
    void loadAnnotations(image.id)
  }

  return (
    <div
      className={`img-row ${selectedId === image.id ? 'selected' : ''}`}
      onClick={open}
      title={`${image.filename} (${image.width}×${image.height}) · SHA256 ${image.sha256.slice(0, 12)}…`}
    >
      <div className="img-row-main">
        <span className="img-name">{image.filename}</span>
        <span className={`badge status-${image.annotation_status}`}>
          {STATUS_LABEL[image.annotation_status] ?? image.annotation_status}
        </span>
      </div>
      <div className="img-row-sub">
        <span>
          {image.width}×{image.height}
        </span>
        <span>
          {image.annotation_count} ann · {image.reviewed_count} rev
        </span>
        {image.category && <span className="chip">{image.category}</span>}
        <select
          className="mini-select"
          value={image.split}
          onClick={(e) => e.stopPropagation()}
          onChange={(e) => void updateImage(image.id, { split: e.target.value })}
          title="Dataset split"
        >
          {Object.entries(SPLIT_LABEL).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </div>
    </div>
  )
}

export function DrawingListSidebar() {
  const images = useWorkspaceStore((s) => s.images)
  const loading = useWorkspaceStore((s) => s.loading)
  const filters = useWorkspaceStore((s) => s.filters)
  const setFilter = useWorkspaceStore((s) => s.setFilter)
  const upload = useWorkspaceStore((s) => s.upload)
  const fileRef = useRef<HTMLInputElement>(null)
  const [categoryDraft, setCategoryDraft] = useState('')

  const categories = Array.from(new Set(images.map((i) => i.category).filter(Boolean)))

  return (
    <aside className="sidebar-left">
      <div className="sidebar-header">
        <h2>Drawings</h2>
        <div className="sidebar-actions">
          <input
            ref={fileRef}
            type="file"
            accept=".png,.jpg,.jpeg"
            multiple
            hidden
            onChange={async (e) => {
              const files = Array.from(e.target.files ?? [])
              if (files.length) await upload(files, categoryDraft)
              e.target.value = ''
            }}
          />
          <button className="btn primary" onClick={() => fileRef.current?.click()} disabled={loading}>
            + Upload
          </button>
          <input
            className="text-input category-input"
            placeholder="category for uploads"
            value={categoryDraft}
            onChange={(e) => setCategoryDraft(e.target.value)}
          />
        </div>
      </div>

      <div className="filters">
        <input
          className="text-input"
          placeholder="Search filename…"
          value={filters.search}
          onChange={(e) => setFilter({ search: e.target.value })}
        />
        <div className="filter-row">
          <select
            className="mini-select"
            value={filters.category}
            onChange={(e) => setFilter({ category: e.target.value })}
          >
            <option value="">All categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
          <select
            className="mini-select"
            value={filters.split}
            onChange={(e) => setFilter({ split: e.target.value })}
          >
            <option value="">All splits</option>
            <option value="train">Train</option>
            <option value="validation">Val</option>
            <option value="test">Test</option>
          </select>
          <select
            className="mini-select"
            value={filters.status}
            onChange={(e) => setFilter({ status: e.target.value })}
          >
            <option value="">Any status</option>
            <option value="not_annotated">Not annotated</option>
            <option value="in_progress">In progress</option>
            <option value="complete">Complete</option>
          </select>
        </div>
      </div>

      <div className="img-list">
        {loading && images.length === 0 && <div className="muted">Loading…</div>}
        {!loading && images.length === 0 && (
          <div className="muted empty-hint">
            No drawings yet. Upload PNG/JPG engineering drawings to start.
          </div>
        )}
        {images.map((img) => (
          <ImageRow key={img.id} image={img} />
        ))}
      </div>

      <div className="sidebar-footer muted">
        {images.length} drawing{images.length === 1 ? '' : 's'}
      </div>
    </aside>
  )
}