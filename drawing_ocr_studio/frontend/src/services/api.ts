import type {
  Annotation,
  BaseModelInfo,
  DatasetInfo,
  DatasetJobInfo,
  DatasetOption,
  DatasetSummary,
  DictionaryCompatibility,
  EvalArtifact,
  EvalCapabilities,
  EvalComparison,
  EvalCreatePayload,
  EvalDatasetOption,
  EvalErrorEntry,
  EvalImageResult,
  EvalLogs,
  EvalModelOption,
  EvalProgress,
  EvalRunDetail,
  EvalRunSummary,
  ExportConfig,
  ExtendedDictionary,
  ImageAnnotationDoc,
  ImageMeta,
  OcrCapabilities,
  OcrClearResult,
  OcrJob,
  OcrMode,
  PolygonRepairResult,
  PresenceConfirmResult,
  PreflightReport,
  PretrainedDictionary,
  Project,
  ReviewSummary,
  RoiSpec,
  SplitPlan,
  TextPresence,
  TrainingCreatePayload,
  TrainingEnvironment,
  TrainingLogs,
  TrainingRunDetail,
  TrainingRunPairResponse,
  TrainingRunSummary,
  TrainingUiSchema,
  ValidationResult,
} from '../types'

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (body?.detail) {
        if (typeof body.detail === 'string') {
          detail = body.detail
        } else if (
          typeof body.detail === 'object' &&
          typeof body.detail.message === 'string'
        ) {
          // e.g. complete-review 409s: {message, unresolved_*}
          detail = body.detail.message
        } else {
          detail = JSON.stringify(body.detail)
        }
      }
    } catch {
      /* keep default */
    }
    throw new Error(detail)
  }
  if (res.status === 204) return undefined as T
  return res.json() as Promise<T>
}

const BASE = ''

export const api = {
  // Projects
  listProjects: (includeArchived = false) =>
    fetch(`${BASE}/api/projects?include_archived=${includeArchived}`).then((r) =>
      json<Project[]>(r)
    ),
  createProject: (name: string, description = '') =>
    fetch(`${BASE}/api/projects`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description }),
    }).then((r) => json<Project>(r)),
  updateProject: (id: string, patch: Partial<Pick<Project, 'name' | 'description' | 'archived'>>) =>
    fetch(`${BASE}/api/projects/${id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }).then((r) => json<Project>(r)),

  // Images
  listImages: (projectId: string, params: Record<string, string> = {}) => {
    const qs = new URLSearchParams(params).toString()
    return fetch(`${BASE}/api/projects/${projectId}/images${qs ? `?${qs}` : ''}`).then(
      (r) => json<ImageMeta[]>(r)
    )
  },
  uploadImages: (projectId: string, files: File[], category = '') => {
    const fd = new FormData()
    for (const f of files) fd.append('files', f)
    return fetch(
      `${BASE}/api/projects/${projectId}/images?category=${encodeURIComponent(category)}`,
      { method: 'POST', body: fd }
    ).then((r) => json<ImageMeta[]>(r))
  },
  updateImage: (imageId: string, patch: { category?: string; split?: string }) =>
    fetch(`${BASE}/api/images/${imageId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }).then((r) => json<ImageMeta>(r)),
  fileUrl: (imageId: string) => `${BASE}/api/images/${imageId}/file`,

  // Annotations
  getAnnotations: (imageId: string) =>
    fetch(`${BASE}/api/images/${imageId}/annotations`).then((r) =>
      json<ImageAnnotationDoc>(r)
    ),
  createAnnotation: (
    imageId: string,
    ann: Pick<
      Annotation,
      'polygon' | 'transcription' | 'orientation' | 'ignore' | 'status' | 'source' | 'ocr_hypotheses'
    >
  ) =>
    fetch(`${BASE}/api/images/${imageId}/annotations`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(ann),
    }).then((r) => json<Annotation>(r)),
  updateAnnotation: (annId: string, patch: Partial<Annotation>) =>
    fetch(`${BASE}/api/annotations/${annId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }).then((r) => json<Annotation>(r)),
  deleteAnnotation: (annId: string) =>
    fetch(`${BASE}/api/annotations/${annId}`, { method: 'DELETE' }).then((r) =>
      json<void>(r)
    ),
  cropUrl: (imageId: string, annCode: string, orientation?: number) => {
    const qs = new URLSearchParams({ annotation_id: annCode })
    if (orientation !== undefined) qs.set('orientation', String(orientation))
    return `${BASE}/api/images/${imageId}/crop?${qs.toString()}`
  },
  exportUrl: (projectId: string) =>
    `${BASE}/api/projects/${projectId}/export/master_annotations.json`,

  // --- Phase 03: OCR capabilities, jobs, review ---
  ocrCapabilities: () =>
    fetch(`${BASE}/api/ocr/capabilities`).then((r) => json<OcrCapabilities>(r)),

  autoAnnotate: (
    imageId: string,
    payload: {
      mode: OcrMode
      resolution_mode?: 'fixed' | 'native' | 'roi' | null
      limit_side_len?: number | null
      rois?: RoiSpec[] | null
      det_model?: string | null
    }
  ) =>
    fetch(`${BASE}/api/images/${imageId}/auto-annotate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => json<OcrJob>(r)),

  listImageJobs: (imageId: string) =>
    fetch(`${BASE}/api/images/${imageId}/ocr-jobs`).then((r) =>
      json<OcrJob[]>(r)
    ),

  getJob: (jobId: string) =>
    fetch(`${BASE}/api/ocr/jobs/${jobId}`).then((r) => json<OcrJob>(r)),

  cancelJob: (jobId: string) =>
    fetch(`${BASE}/api/ocr/jobs/${jobId}/cancel`, { method: 'POST' }).then((r) =>
      json<{ cancelled: boolean; status: string; detail?: string }>(r)
    ),

  clearOcrAnnotations: (
    imageId: string,
    opts: { includeReviewed?: boolean; dryRun?: boolean } = {}
  ) => {
    const q = new URLSearchParams()
    if (opts.includeReviewed) q.set('include_reviewed', 'true')
    if (opts.dryRun) q.set('dry_run', 'true')
    const qs = q.toString()
    return fetch(
      `${BASE}/api/images/${encodeURIComponent(imageId)}/ocr-annotations${
        qs ? `?${qs}` : ''
      }`,
      { method: 'DELETE' }
    ).then((r) => json<OcrClearResult>(r))
  },

  reviewSummary: (imageId: string) =>
    fetch(`${BASE}/api/images/${imageId}/review-summary`).then((r) =>
      json<ReviewSummary>(r)
    ),

  completeReview: (
    imageId: string,
    payload: { confirm_geometry?: boolean; confirm_transcription?: boolean }
  ) =>
    fetch(`${BASE}/api/images/${imageId}/complete-review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => json<ReviewSummary>(r)),

  reviewAnnotation: (
    annotationId: string,
    payload: {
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
      text_presence?: TextPresence | null
      transcription?: string | null
    }
  ) =>
    fetch(`${BASE}/api/annotations/${annotationId}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => json<Annotation>(r)),

  recognizeAnnotation: (annotationId: string, mode: OcrMode = 'det_paddle') =>
    fetch(`${BASE}/api/annotations/${annotationId}/recognize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    }).then((r) => json<Annotation>(r)),

  // --- Phase 04: dataset builder ---
  datasetSummary: (projectId: string, dictionaryPath = '') =>
    fetch(`${BASE}/api/projects/${projectId}/dataset-summary` +
      (dictionaryPath ? `?dictionary_path=${encodeURIComponent(dictionaryPath)}` : '')
    ).then((r) =>
      json<DatasetSummary>(r)
    ),

  validateDataset: (cfg: Partial<ExportConfig>) =>
    fetch(`${BASE}/api/datasets/validate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    }).then((r) => json<ValidationResult>(r)),

  previewSplit: (cfg: Partial<ExportConfig>) =>
    fetch(`${BASE}/api/datasets/preview-split`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    }).then((r) => json<SplitPlan>(r)),

  exportDataset: (cfg: ExportConfig) =>
    fetch(`${BASE}/api/datasets/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    }).then((r) =>
      json<{ job_id: string; dataset_id: string; version: string }>(r)
    ),

  listDatasets: () => fetch(`${BASE}/api/datasets`).then((r) => json<DatasetInfo[]>(r)),

  getDataset: (datasetId: string) =>
    fetch(`${BASE}/api/datasets/${datasetId}`).then((r) => json<DatasetInfo>(r)),

  getDatasetJob: (jobId: string) =>
    fetch(`${BASE}/api/datasets/jobs/${jobId}`).then((r) => json<DatasetJobInfo>(r)),

  cancelDatasetJob: (jobId: string) =>
    fetch(`${BASE}/api/datasets/jobs/${jobId}/cancel`, { method: 'POST' }).then((r) =>
      json<{ cancelled: boolean }>(r)
    ),

  versionStatistics: (datasetId: string, version: string) =>
    fetch(
      `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/statistics`
    ).then((r) => json<Record<string, unknown>>(r)),

  versionValidationReport: (datasetId: string, version: string) =>
    fetch(
      `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/validation-report`
    ).then((r) => json<ValidationResult>(r)),

  versionExportReport: (datasetId: string, version: string) =>
    fetch(
      `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/export-report`
    ).then((r) => json<Record<string, unknown>>(r)),

  datasetFileUrl: (datasetId: string, version: string, rel = '') =>
    `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/files?rel=${encodeURIComponent(rel)}`,

  datasetDownloadUrl: (datasetId: string, version: string) =>
    `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/download`,

  openDatasetFolder: (datasetId: string, version: string) =>
    fetch(
      `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/open-folder`,
      { method: 'POST' }
    ).then((r) => json<{ opened: string }>(r)),

  getDictionary: () =>
    fetch(`${BASE}/api/datasets/dictionary`).then((r) => json<PretrainedDictionary>(r)),

  dictionaryCompatibility: (projectId = '') =>
    fetch(
      `${BASE}/api/datasets/dictionary/compatibility?project_id=${encodeURIComponent(projectId)}`
    ).then((r) => json<DictionaryCompatibility>(r)),

  materializeDictionary: (projectIds: string[]) =>
    fetch(`${BASE}/api/datasets/dictionary/materialize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_ids: projectIds }),
    }).then((r) => json<ExtendedDictionary>(r)),

  confirmPresence: (projectId: string) =>
    fetch(`${BASE}/api/projects/${projectId}/confirm-presence`, {
      method: 'POST',
    }).then((r) => json<PresenceConfirmResult>(r)),

  repairPolygons: (projectId: string) =>
    fetch(`${BASE}/api/projects/${projectId}/repair-polygons`, {
      method: 'POST',
    }).then((r) => json<PolygonRepairResult>(r)),

  // --- Phase 05: training ---
  trainingEnvironment: (force = false) =>
    fetch(`${BASE}/api/training/environment?force=${force}`).then((r) =>
      json<TrainingEnvironment>(r)
    ),

  trainingBaseModels: (verify = false) =>
    fetch(`${BASE}/api/training/base-models?verify=${verify}`).then((r) =>
      json<BaseModelInfo[]>(r)
    ),

  trainingDatasetOptions: () =>
    fetch(`${BASE}/api/training/dataset-options`).then((r) =>
      json<DatasetOption[]>(r)
    ),

  trainingPresets: () =>
    fetch(`${BASE}/api/training/presets`).then((r) => json<TrainingUiSchema>(r)),

  trainingPreflight: (payload: Record<string, unknown>) =>
    fetch(`${BASE}/api/training/preflight`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => json<PreflightReport>(r)),

  createTrainingRun: (payload: TrainingCreatePayload) =>
    fetch(`${BASE}/api/training/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => json<TrainingRunSummary | TrainingRunPairResponse>(r)),

  createSmokeRun: (overrides: Record<string, unknown> = {}, start = true) =>
    fetch(`${BASE}/api/training/smoke`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ overrides, start }),
    }).then((r) => json<TrainingRunSummary>(r)),

  listTrainingRuns: () =>
    fetch(`${BASE}/api/training/runs`).then((r) => json<TrainingRunSummary[]>(r)),

  getTrainingRun: (runId: string) =>
    fetch(`${BASE}/api/training/runs/${encodeURIComponent(runId)}`).then((r) =>
      json<TrainingRunDetail>(r)
    ),

  startTrainingRun: (runId: string) =>
    fetch(`${BASE}/api/training/runs/${encodeURIComponent(runId)}/start`, {
      method: 'POST',
    }).then((r) => json<TrainingRunSummary>(r)),

  stopTrainingRun: (runId: string) =>
    fetch(`${BASE}/api/training/runs/${encodeURIComponent(runId)}/stop`, {
      method: 'POST',
    }).then((r) => json<TrainingRunSummary>(r)),

  resumeTrainingRun: (runId: string) =>
    fetch(`${BASE}/api/training/runs/${encodeURIComponent(runId)}/resume`, {
      method: 'POST',
    }).then((r) => json<TrainingRunSummary>(r)),

  trainingLogs: (runId: string, offset = 0, limit = 200) =>
    fetch(
      `${BASE}/api/training/runs/${encodeURIComponent(runId)}/logs?offset=${offset}&limit=${limit}`
    ).then((r) => json<TrainingLogs>(r)),

  exportTrainingInference: (
    runId: string,
    payload: { checkpoint?: string; fixture_image_ids?: string[] } = {}
  ) =>
    fetch(
      `${BASE}/api/training/runs/${encodeURIComponent(runId)}/export-inference`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ).then((r) => json<{ started: boolean; run_id: string; run_dir: string }>(r)),

  trainingFileUrl: (runId: string, rel: string) =>
    `${BASE}/api/training/runs/${encodeURIComponent(runId)}/files?rel=${encodeURIComponent(rel)}`,

  openTrainingRunFolder: (runId: string) =>
    fetch(
      `${BASE}/api/training/runs/${encodeURIComponent(runId)}/open-folder`,
      { method: 'POST' }
    ).then((r) => json<{ opened: string }>(r)),

  // --- Phase 06: detection evaluation & model comparison ---
  evaluationCapabilities: () =>
    fetch(`${BASE}/api/evaluation/capabilities`).then((r) =>
      json<EvalCapabilities>(r)
    ),

  evaluationEnvironment: (force = false) =>
    fetch(`${BASE}/api/evaluation/environment?force=${force}`).then((r) =>
      json<TrainingEnvironment>(r)
    ),

  evaluationDatasets: () =>
    fetch(`${BASE}/api/evaluation/datasets`).then((r) =>
      json<EvalDatasetOption[]>(r)
    ),

  evaluationModels: (datasetId = '', versionLabel = '') => {
    const qs = new URLSearchParams({
      dataset_id: datasetId,
      version_label: versionLabel,
    }).toString()
    return fetch(`${BASE}/api/evaluation/models?${qs}`).then((r) =>
      json<EvalModelOption[]>(r)
    )
  },

  createEvaluationRun: (payload: EvalCreatePayload) =>
    fetch(`${BASE}/api/evaluation/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then((r) => json<EvalRunSummary>(r)),

  listEvaluationRuns: () =>
    fetch(`${BASE}/api/evaluation/runs`).then((r) =>
      json<EvalRunSummary[]>(r)
    ),

  getEvaluationRun: (runId: string) =>
    fetch(`${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}`).then(
      (r) => json<EvalRunDetail>(r)
    ),

  startEvaluationRun: (runId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/start`,
      { method: 'POST' }
    ).then((r) => json<EvalRunSummary>(r)),

  cancelEvaluationRun: (runId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/cancel`,
      { method: 'POST' }
    ).then((r) => json<EvalRunSummary>(r)),

  evaluationProgress: (runId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/progress`
    ).then((r) => json<EvalProgress | null>(r)),

  evaluationLogs: (runId: string, offset = 0, limit = 200) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/logs?offset=${offset}&limit=${limit}`
    ).then((r) => json<EvalLogs>(r)),

  evaluationMetrics: (runId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/metrics`
    ).then((r) => json<Record<string, unknown>>(r)),

  evaluationImages: (runId: string, modelId = '') => {
    const qs = new URLSearchParams({ model_id: modelId }).toString()
    return fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/images?${qs}`
    ).then((r) => json<EvalImageResult[]>(r))
  },

  evaluationErrors: (runId: string, params: Record<string, string> = {}) => {
    const qs = new URLSearchParams(params).toString()
    return fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/errors${qs ? `?${qs}` : ''}`
    ).then((r) => json<EvalErrorEntry[]>(r))
  },

  reviewEvaluationError: (
    runId: string,
    payload: { model_id: string; error_id: string; labels: string[]; note?: string }
  ) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/errors/review`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ).then((r) => json<EvalErrorEntry>(r)),

  exportEvaluationHardCases: (runId: string, format: 'json' | 'csv' = 'json') =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/export-hard-cases`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ format }),
      }
    ).then((r) =>
      json<{ run_id: string; path: string; count: number; relative: string }>(r)
    ),

  evaluationArtifacts: (runId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/artifacts`
    ).then((r) => json<EvalArtifact[]>(r)),

  evaluationFileUrl: (runId: string, rel: string) =>
    `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/file?rel=${encodeURIComponent(rel)}`,

  openEvaluationRunFolder: (runId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/open-folder`,
      { method: 'POST' }
    ).then((r) => json<{ opened: string }>(r)),

  compareEvaluationRuns: (runId: string, otherId: string) =>
    fetch(
      `${BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/compare/${encodeURIComponent(otherId)}`
    ).then((r) => json<EvalComparison>(r)),
}