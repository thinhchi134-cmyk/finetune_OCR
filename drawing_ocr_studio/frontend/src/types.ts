export type Pt = [number, number]

export type AnnoStatus = 'proposed' | 'reviewed' | 'ignored' | 'rejected'
export type Tool = 'select' | 'rect' | 'polygon'
export type SaveState = 'saved' | 'dirty' | 'saving' | 'error'

// --- Phase 03: separated verification states ---
export type GeometryStatus = 'proposed' | 'reviewed' | 'rejected' | 'ignored'
export type TranscriptionStatus = 'missing' | 'proposed' | 'reviewed' | 'unreadable'
export type TextPresence = 'unknown' | 'text' | 'non_text' | 'ambiguous'
export type OcrMode = 'det_only' | 'det_paddle' | 'det_paddle_tesseract'

export interface Project {
  id: string
  name: string
  description: string
  archived: boolean
  created_at: string
  image_count: number
  annotated_image_count: number
}

export interface ImageMeta {
  id: string
  project_id: string
  filename: string
  sha256: string
  width: number
  height: number
  category: string
  split: string
  annotation_status: string
  annotation_count: number
  reviewed_count: number
  geometry_complete: boolean
  transcription_complete: boolean
  review_state: string
  created_at: string
}

export interface OcrHypothesis {
  engine: string
  /** Production hypothesis dicts carry raw_text; legacy free-form used text. */
  raw_text?: string
  text?: string
  confidence?: number | null
  model_version?: string
  status?: string
  error?: string | null
  device?: string | null
  latency_ms?: number
  notes?: string
}

/** Display text of a hypothesis regardless of producer shape. */
export function hypothesisText(h: OcrHypothesis): string {
  return h.raw_text ?? h.text ?? ''
}

export interface Annotation {
  /** Internal primary key — unambiguous CRUD identifier (ann_code is only
   *  unique within a project). Empty for not-yet-persisted local annotations. */
  id: string
  annotation_id: string
  polygon: Pt[]
  transcription: string
  orientation: number
  ignore: boolean
  status: AnnoStatus
  source: string
  ocr_hypotheses: OcrHypothesis[]
  suggested_transcription?: string
  geometry_status?: GeometryStatus
  transcription_status?: TranscriptionStatus
  text_presence?: TextPresence
  provenance?: Record<string, unknown>
  created_at: string | null
  updated_at: string | null
  /** Client-side only: true until confirmed persisted on the server. */
  _new?: boolean
}

export interface ImageAnnotationDoc {
  schema_version: string
  image_id: string
  image_path: string
  width: number
  height: number
  annotations: Annotation[]
}

// --- Phase 03: OCR jobs, capabilities, review ---

export interface OcrJob {
  id: string
  project_id: string
  image_id: string
  status: string
  mode: string
  detections_count: number
  proposed_count: number
  duplicates_skipped: number
  reviewed_untouched: number
  cancel_requested: boolean
  error: string
  run_dir: string
  device: string
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface OcrCapabilities {
  worker_python: string
  worker_python_exists: boolean
  pipeline_root: string
  det_model: string
  det_model_cached: boolean
  rec_model: string
  rec_model_cached: boolean
  model_root: string
  device: string
  allow_cpu_fallback: boolean
  resolution: { mode: string; limit_side_len: number }
  tesseract: { exe: string; exists: boolean; languages: string }
  modes: Record<string, boolean>
  worker: Record<string, unknown> & { alive?: boolean }
  warnings: string[]
  ready: boolean
}

export interface ReviewSummary {
  image_id: string
  total_annotations: number
  geometry: Record<string, number>
  transcription: Record<string, number>
  text_presence: Record<string, number>
  ignored_count: number
  geometry_complete: boolean
  transcription_complete: boolean
  review_state: string
  pending_jobs: OcrJob[]
  unresolved_geometry: string[]
  unresolved_transcription: string[]
}

export interface OcrClearResult {
  dry_run: boolean
  deleted: number
  will_delete: number
  kept_ocr_reviewed: number
  kept_human: number
  by_detector: Record<string, number>
}

export interface RoiSpec {
  name?: string
  bbox: [number, number, number, number]
}

export const ACTIVE_JOB_STATES = [
  'queued',
  'initializing',
  'detecting',
  'cropping',
  'recognizing',
  'saving',
]

export function isJobActive(job: OcrJob | null): boolean {
  return !!job && ACTIVE_JOB_STATES.includes(job.status)
}

// --- Phase 04: dataset builder ---

export const DATASET_JOB_STATES = [
  'queued',
  'validating',
  'splitting',
  'exporting_detection',
  'exporting_recognition',
  'generating_previews',
  'verifying',
]

export function isDatasetJobActive(job: DatasetJobInfo | null): boolean {
  return !!job && DATASET_JOB_STATES.includes(job.status)
}

export interface DatasetVersionInfo {
  id?: string
  version: string
  created_at: string
  dataset_dir: string
  dictionary_hash?: string
  label_format_version?: string
  model_family?: string
}

export interface DatasetInfo {
  id: string
  name: string
  created_at: string
  updated_at: string
  versions: DatasetVersionInfo[]
  latest_job: string | null
}

export interface DatasetJobInfo {
  id: string
  dataset_id: string
  version: string
  status: string
  images_processed: number
  annotations_processed: number
  crops_generated: number
  progress_message: string
  cancel_requested: boolean
  error: string
  dataset_dir: string | null
  staging_dir: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface DatasetSummary {
  project_id: string
  total_drawings: number
  geometry_complete_drawings: number
  transcription_complete_drawings: number
  reviewed_geometry_count: number
  reviewed_transcription_count: number
  proposed_annotation_count: number
  rejected_annotation_count: number
  ignored_annotation_count: number
  unreadable_annotation_count: number
  presence_unconfirmed_count: number
  bad_polygon_count: number
  eligible_detection_images: number
  eligible_recognition_samples: number
  excluded_images: Array<{ image_id: string; filename?: string; reasons?: Array<{ reason: string; explanation?: string }> }>
  excluded_annotations_count: number
  validation_status: string
  blocking_errors: Array<Record<string, unknown>>
  dictionary: { source: string; size: number; hash: string; path?: string | null }
  note: string
}

export interface ValidationIssue {
  reason: string
  explanation?: string
  filename?: string
  image_id?: string
  annotation_id?: string
}

export interface ValidationResult {
  status: string
  blocking_errors: ValidationIssue[]
  warnings: ValidationIssue[]
  information: ValidationIssue[]
  excluded_images: Array<Record<string, unknown>>
  excluded_annotations: Array<Record<string, unknown>>
  images: Record<string, Record<string, unknown>>
}

export interface SplitPlan {
  strategy: string
  seed: number
  ratios: Record<string, number>
  assignments: Record<string, string>
  group_counts: Record<string, number>
  achieved_ratios: Record<string, number>
  warnings: Array<Record<string, unknown>>
  leakage_errors: Array<Record<string, unknown>>
  near_duplicate_pairs: Array<Array<Record<string, unknown>>>
}

export interface PretrainedDictionary {
  source: string
  model: string
  size: number
  hash: string
  characters: string[]
}

export interface DictionaryCompatibility {
  pretrained_size: number
  pretrained_hash: string
  active_size: number
  active_hash: string
  using_pretrained: boolean
  dataset_character_count: number
  total_transcription_chars: number
  unsupported_char_count: number
  unsupported_characters: Record<string, { count: number; codepoint: string }>
  unrepresentable_characters?: Record<string, { count: number; codepoint: string }>
  coverage_percent: number
  proposed_extension: string[]
  proposed_extension_is_append_only: boolean
  note: string
}

export interface ExtendedDictionary {
  path: string
  name: string
  size: number
  hash: string
  pretrained_size: number
  added_characters: string[]
  unrepresentable_characters?: Record<string, { count: number; codepoint: string }>
  append_only: boolean
  note: string
}

export interface PresenceConfirmResult {
  project_id: string
  updated: number
  skipped: Record<string, number>
  note: string
}

export interface PolygonRepairItem {
  annotation_id: string
  internal_id: string
  image_id: string
  filename?: string
  status?: string
  reasons: string[]
  old_polygon: number[][]
  new_polygon?: number[][]
  strategy?: string
  note?: string
}

export interface PolygonRepairResult {
  project_id: string
  checked: number
  bad_found: number
  repaired: number
  unrepairable: number
  by_reason: Record<string, number>
  other_geometry_errors_untouched?: Record<string, number>
  repaired_items: PolygonRepairItem[]
  unrepairable_items: PolygonRepairItem[]
  note: string
}

export interface ExportConfig {
  dataset_name: string
  version: string
  project_ids: string[]
  categories?: string[]
  types?: Array<'det' | 'rec'>
  split_strategy?: 'manual' | 'drawing_group' | 'project_group'
  ratios?: { train: number; val: number; test: number }
  seed?: number
  dictionary?: { mode: 'imported'; path: string }
}

// --- Phase 05: model fine-tuning (PP-OCRv5_server_det) ---

export const TRAINING_ACTIVE_STATES = ['created', 'queued', 'running']
export const TRAINING_FINAL_STATES = ['completed', 'failed', 'cancelled']

export function isTrainingActive(status: string | null | undefined): boolean {
  return !!status && TRAINING_ACTIVE_STATES.includes(status)
}

/** Response of POST /runs when task='both' (single task → bare summary). */
export interface TrainingRunPairResponse {
  runs: TrainingRunSummary[]
  started: boolean
}

export interface TrainingOverrideEntry {
  key: string
  type: 'int' | 'pair' | 'bool'
  label?: string
  min?: number
  max?: number
  smoke_default?: number | number[] | boolean
  safe_max_8gb_gpu?: number
  /** When present, the knob only applies to these fine-tuning tasks. */
  tasks?: Array<'det' | 'rec'>
}

export interface TrainingUiSchema {
  editable: TrainingOverrideEntry[]
  system: string[]
  unsupported: Array<{ key: string; reason: string }>
}

export interface TrainingEnvironment {
  collected_utc: string
  backend_python: string
  platform: string
  training_python: {
    error?: string
    python?: string
    executable?: string
    packages?: Record<string, string | null>
  }
  gpu: { gpus: Array<Record<string, unknown>> } | null
  repo: Record<string, unknown> & { error?: string }
  disk: Record<string, unknown> & { error?: string }
  warnings: string[]
}

export interface BaseModelInfo {
  name: string
  kind: string
  filename: string
  url: string
  source_doc: string
  expected_size_bytes: number | null
  expected_sha256: string | null
  note?: string
  path: string
  status: string
  verified_utc: string
  size_bytes?: number
  sha256?: string
}

export interface DatasetOption {
  dataset_id: string
  version_label: string
  dataset_dir: string
  label_format_version: string
  model_family: string
  created_at: string
  det_train_lines: number
  det_val_lines: number
  /** Phase 06 B2 — rec crop counts (0/absent on versions without rec data). */
  rec_train_lines?: number
  rec_val_lines?: number
  rec_dict_ok?: boolean
  blocking_errors: number
  usable_for_training: boolean
}

export interface PreflightCheck {
  name: string
  ok: boolean
  detail: string
  blocking: boolean
}

export interface PreflightReport {
  ok: boolean
  checks: PreflightCheck[]
  warnings: string[]
  collected_utc?: string
  error?: string
}

export interface TrainingCheckpointInfo {
  path: string
  filename: string
  rel_path?: string
  size_bytes: number
}

export interface TrainingRunSummary {
  id: string
  run_id: string
  kind: 'smoke' | 'real'
  task: 'det' | 'rec'
  status: string
  test_only: boolean
  dataset_id: string
  dataset_version: string
  base_model_name: string
  run_dir: string
  epoch: number
  total_epochs: number
  global_step: number
  loss: number
  lr: number
  progress_message: string
  error: string
  resumed_from: string
  duration_s: number
  cancel_requested: boolean
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface TrainingRunDetail extends TrainingRunSummary {
  overrides: Record<string, unknown>
  config_info: Record<string, unknown> & {
    resume_kind?: 'full' | 'weights_only'
    resume_checkpoint?: string
    resume_override?: Record<string, string>
  }
  full_resume_supported?: boolean
  process_info: Record<string, unknown> & {
    pid?: number
    exit_code?: number | null
    command?: string[]
  }
  metrics_latest: Record<string, number | string | boolean>
  metrics_history: Array<Record<string, number | string | boolean>>
  best_checkpoint: {
    path?: string
    metric?: string
    value?: number | null
    epoch?: number | null
    note?: string
  }
  checkpoints: TrainingCheckpointInfo[]
  gpu_stats: Record<string, unknown>
  authorization: Record<string, unknown>
  export_info: Record<string, unknown> & { status?: string; error?: string }
  base_model_path: string
  base_model_sha256: string
  events: Array<{ level: string; message: string; ts: string }>
}

export interface TrainingLogs {
  run_id: string
  lines: string[]
  next_offset: number
  total_lines: number
  eof: boolean
}

export interface TrainingCreatePayload {
  kind: 'smoke' | 'real'
  /** 'both' = create+start a det and a rec run (real only; sequential queue). */
  task?: 'det' | 'rec' | 'both'
  overrides?: Record<string, unknown>
  dataset_id?: string
  dataset_version?: string
  authorization?: {
    authorized: boolean
    note: string
    geometry_review_confirmed: boolean
  }
  base_model_index?: number
}
// --- Phase 06: detection evaluation & model comparison ---

export const EVALUATION_ACTIVE_STATES = [
  'created',
  'preflight',
  'queued',
  'initializing',
  'warming_up',
  'evaluating',
  'matching',
  'analyzing',
  'generating_artifacts',
  'verifying',
  'cancelling',
]
export const EVALUATION_FINAL_STATES = ['completed', 'failed', 'cancelled']

export function isEvaluationActive(status: string | null | undefined): boolean {
  return !!status && EVALUATION_ACTIVE_STATES.includes(status)
}

/** Human FP review taxonomy (backend contracts.FP_REVIEW_TAXONOMY). */
export const FP_REVIEW_TAXONOMY = [
  'circular_structural_symbol',
  'rectangular_structural_symbol',
  'pile_symbol',
  'grid_intersection',
  'dimension_line',
  'arrowhead',
  'hatch_pattern',
  'structural_wall_or_column',
  'table_border',
  'drawing_frame',
  'leader_line',
  'other_geometric_symbol',
  'unknown',
]

export const RESOLUTION_CANDIDATES: Array<number | string> = [
  960, 1536, 1920, 2560, 3000, 'native',
]

export interface EvalCapabilities {
  capabilities: Record<string, unknown>
  worker_script: string
  worker_script_exists: boolean
  gpu_lock: (Record<string, unknown> & { owner?: string; pid?: number }) | null
  model_dir_rule: string
}

export interface EvalDatasetOption {
  dataset_id: string
  version_label: string
  dataset_dir: string
  model_family: string
  label_format_version: string
  created_at: string
  det_val_lines: number
  det_test_lines: number
  blocking_errors: number
  usable_for_evaluation: boolean
}

export interface EvalModelOption {
  model_id: string
  kind: string
  name?: string
  model_type?: string
  architecture?: string
  test_only: boolean
  needs_prepare_export: boolean
  source_checkpoint?: string
  source_sha256?: string
  training_run_id?: string | null
  training_dataset_id?: string | null
  training_dataset_version?: string | null
  contaminated?: boolean
  independence?: string
  production_candidate?: boolean
}

export interface EvalModelSummary {
  model_id: string
  name?: string
  kind?: string
  test_only?: boolean
}

export interface EvalRunSummary {
  run_id: string
  status: string
  dataset_id: string
  dataset_version: string
  partition: string
  mode: string
  models: EvalModelSummary[]
  any_test_only: boolean
  baseline_model_id: string
  current_model: string
  progress_message: string
  processed_images: number
  total_images: number
  failed_images: number
  error: string
  duration_s: number | null
  config_hash: string
  cancel_requested: boolean
  created_at: string
  started_at: string
  finished_at: string
}

export interface EvalRunDetail extends EvalRunSummary {
  run_dir: string
  models_full: Array<Record<string, unknown>>
  config: Record<string, unknown>
  authorization: Record<string, unknown>
  process_info: Record<string, unknown> & { pid?: number; command?: string[] }
  metrics_summary: Record<string, unknown>
  events: Array<{ level: string; message: string; ts: string }>
}

export interface EvalLogs {
  run_id: string
  lines: string[]
  next_offset: number
  total_lines: number
  eof: boolean
}

export interface EvalProgress {
  stage?: string
  message?: string
  current_model?: string
  processed?: number
  total?: number
  failed?: number
  updated_utc?: string
}

export interface EvalErrorEntry {
  error_id: string
  image_id: string
  model_id: string
  side?: string
  index?: number
  /** Official TP/FP/FN status of this record (Phase 06F item 5). */
  status?: 'tp' | 'fp' | 'fn' | 'ignore' | 'invalid'
  categories?: string[]
  evidence?: Record<string, unknown>
  polygon?: number[][]
  review_status?: string
  review_labels?: string[] | null
  review_note?: string
  review_history?: Array<{ ts: string; labels: string[]; note: string }>
  dir_name?: string
}

export interface EvalImageResult {
  model_id: string
  image_id: string
  official: Record<string, number> | null
  adapter: Record<string, unknown> | null
  overlays: string[]
}

export interface EvalArtifact {
  path: string
  size: number
}

export interface EvalComparison {
  runs: EvalRunSummary[]
  metrics: Array<Record<string, unknown>>
  compatible: boolean
  notes: string[]
  same_config_hash: boolean
}

export interface EvalCreatePayload {
  run_name?: string
  dataset_id: string
  dataset_version: string
  partition?: 'val' | 'test'
  mode?: 'A' | 'B'
  models: Array<{ model_id: string; config?: Record<string, unknown> }>
  baseline_model_id: string
  resolution?: number | string
  resize_policy?: string
  box_type?: string
  thresh?: number
  box_thresh?: number
  unclip_ratio?: number
  warmup?: number
  repeats?: number
  diag_thresholds?: Record<string, number>
  text_size_bins?: number[]
  category_filters?: string[]
  seed?: number
  resolution_benchmark?: {
    enabled: boolean
    candidates: Array<number | string>
  }
  performance_repeats?: number
  test_authorization?: { authorized: boolean; note: string }
}
