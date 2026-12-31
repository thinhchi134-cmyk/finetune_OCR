# Drawing OCR Training Studio

Local web application for annotating engineering raster drawings, building OCR
training datasets and (in later phases) fine-tuning and evaluating PaddleOCR
models on engineering drawings.

**Current scope: Studio Phase 01 (application foundation) + Phase 02
(annotation workspace) + Phase 03 (automatic annotation & review) + Phase 04
(dataset validation & training-dataset export) + Phase 05 (PP-OCRv5_server_det
fine-tuning: orchestration, Training UI, inference export & verification).**
Phases 06-08 (evaluation, model registry, dictionary training strategy) are not
implemented yet; the folder placeholders exist under `backend/`.

Phase 05 detail: `docs/specs/PHASE_05.md` (reconstruction), status:
`docs/IMPLEMENTATION_STATUS.md`, design decisions: `docs/DECISIONS.md`,
E2E evidence: `docs/evidence/phase_05c/`.

This is a separate experimental application. It does not touch the existing
Drawing OCR production pipeline, and it never modifies original images.

## Features (Phase 01-02)

- Project management: create / rename / archive, per-project data isolation.
- Drawing import: PNG / JPG / JPEG at **original resolution** (never resized);
  records filename, width, height, SHA256, category, dataset split and
  annotation status; search and filter the drawing list.
- Annotation workspace:
  - Konva canvas over the original image: wheel zoom around cursor, pan
    (space-drag or middle button), fit-to-viewport.
  - Tools: select/move (V), rectangle (R), polygon (P) with click-to-add
    vertices, vertex dragging, whole-annotation dragging.
  - Undo / redo, annotation ID labels, visibility toggle, prev/next navigation.
  - All stored polygon coordinates are in **original-image coordinates**,
    independent of zoom/pan (covered by `tests/coordinateTransform.test.ts`).
  - Keyboard: V / R / P, Space pan, Delete, Enter (save + next), Ctrl+Z,
    Ctrl+Shift+Z, Ctrl+S; shortcuts are disabled while typing in fields.
  - Autosave (debounced) with save-state indicator; data lives in SQLite, so
    closing and reopening the app loses nothing.
- Annotation editor (right sidebar): transcription (stored verbatim, Unicode),
  review status (proposed / reviewed / ignored / rejected), reading orientation
  (0/90/180/270), ignore flag, source, OCR hypotheses, and a
  **perspective-rectified crop preview** at original available resolution.
- Master annotation export: versioned JSON schema 1.0 per image and per
  project (`/api/projects/{id}/export/master_annotations.json`).
- Phase 03 — automatic annotation & review: GPU auto-annotation through an
  isolated worker process (`PP-OCRv5_server_det` + `PP-OCRv5_server_rec`,
  optional Tesseract fallback), proposals always start as `proposed`;
  per-annotation review actions (accept/reject geometry, set/verify
  transcription, presence, ignore) with geometry-complete /
  transcription-complete confirmation gates.
- Phase 04 — dataset validation & export: per-project readiness summary,
  pre-export validation (blocking errors / warnings / information with
  machine-readable exclusion reasons), deterministic train/val/test splits
  (manual / by-drawing / by-project, seeded, leakage-checked), and immutable
  versioned exports in PaddleOCR layout (`det/` + `rec/` label files,
  rectified crops, character dictionary, previews, checksums, statistics,
  validation/export reports). Integrity is re-verified after every export and
  smoke-tested against the official paddlex dataset checker when available.
  Dataset Builder UI at `/datasets`.
- Phase 05 — PP-OCRv5_server_det fine-tuning (official PaddleOCR subprocess):
  training environment probe + base-model SHA256 verification, whitelist-only
  config overrides (architecture/loss/transforms stay official), synthetic
  TEST-ONLY smoke runs vs gated real runs (authorization + validated immutable
  dataset export required), run queue with live log/metric/checkpoint tracking,
  stop/resume, GPU-lock, stale-run recovery, and 05D inference export +
  verification via official `export_model.py`/`infer_det.py` on fixture images
  (original-coordinate polygons, export report). Training UI at `/training`.
  Smoke checkpoints are always marked TEST-ONLY and never become production
  candidates.

## Technology stack

- Backend: Python, FastAPI, SQLite, SQLAlchemy, OpenCV, Pillow, NumPy.
- Frontend: React, TypeScript, Vite, Konva (react-konva), Zustand.
- Deployment: Windows, localhost only, default `127.0.0.1:8080`.

## Installation (Windows, from `drawing_ocr_studio/`)

Requires: Python 3.12+, Node 18+.

```powershell
# one-time setup (isolated venv; the global Python environment is untouched)
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

Manual equivalent:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python.exe -m pip install --upgrade pip
backend/.venv/Scripts/python.exe -m pip install fastapi "uvicorn[standard]" sqlalchemy python-multipart pillow numpy opencv-python-headless pytest httpx

cd frontend
npm install
npm run build
cd ..
```

## Launch

```powershell
backend/.venv/Scripts/python.exe run.py
# or: powershell -ExecutionPolicy Bypass -File scripts/run.ps1
```

Then open <http://127.0.0.1:8080>. Host/port are configurable in
`configs/app_config.json` (or `STUDIO_HOST` / `STUDIO_PORT` env vars).

For frontend development with hot reload, run `npm run dev` in `frontend/`
(Vite proxies `/api` to port 8080).

## Tests

```powershell
backend/.venv/Scripts/python.exe -m pytest tests -q     # backend API tests
cd frontend; npm run test                                # coordinate-transform tests
```

## UI evidence

`node scripts/capture_evidence.mjs` drives a headless browser (Chrome/Edge)
against the running server and writes screenshots plus
`evidence/evidence_summary.json` and a sample master-annotation export into
`evidence/`. The committed screenshots in `evidence/` were produced this way
on 2026-12-24 with `tests/fixtures/drawing_002.png` (4123x1998) and
`pile_layout.png` (2048x1247).

Phase 04 evidence runs against a **copy** of the workspace on a spare port so
production data is never written by the capture:

```powershell
# copy workspace + DB (SQLite backup API), then:
$env:STUDIO_PORT = "8092"
$env:STUDIO_WORKSPACE = "<path-to-copy>"
backend/.venv/Scripts/python.exe run.py
# in another shell:
backend/.venv/Scripts/python.exe scripts/phase04_evidence_setup.py http://127.0.0.1:8092
node scripts/capture_evidence_phase04.mjs --url http://127.0.0.1:8092
```

It writes `evidence/10_*.png` … `16_*.png`,
`evidence/evidence_summary_phase04.json` and sample label exports.

## Layout

```text
drawing_ocr_studio/
    backend/
        api/          FastAPI routers (projects, images, annotations, ocr, datasets, training)
        database/     SQLAlchemy models + session (schema v4: datasets, jobs, versions,
                      training_runs, training_events)
        schemas/      Pydantic schemas (master annotation schema 1.0)
        services/     storage (SHA256, dims), crop rectification, annotations
        datasets/     eligibility, validation, splitting, dictionary, statistics,
                      exporter, job manager (Phase 04)
        training/     environment, base_models, config_gen, runs, orchestrator,
                      logparser, synthetic, gpulock, export (Phase 05)
        annotation/ ocr/ evaluation/   (later phases)
        main.py       app factory
    frontend/src/
        canvas/       Konva stage + pure coordinate transforms
        components/   sidebar, toolbar, inspector, status bar
        pages/        projects page, annotation workspace, dataset builder, training
        services/     API client
        stores/       Zustand stores (projects, workspace, annotations, ocr, dataset,
                      training, ui)
    workspace/        SQLite DB + uploaded originals (projects/<id>/images)
                      + datasets/<dataset_id>/<version>/ published exports
                      + training_runs/<run_id>/ training run dirs (Phase 05)
    tests/            pytest API tests, vitest coordinate tests, fixtures
    configs/          app_config.json (host/port)
    scripts/          setup.ps1, run.ps1, capture_evidence*.mjs,
                      phase04_evidence_setup.py, phase05b_smoke.py, check_schema.py
    docs/             specs (PHASE_05.md), IMPLEMENTATION_STATUS.md, DECISIONS.md,
                      evidence/ (phase 05C/05D E2E evidence)
    evidence/         screenshots + generated UI verification reports
```

## Data & safety notes

- Original images are stored byte-identical; crops are computed on the fly.
- Transcriptions are stored exactly as typed (no auto-correction, no character
  replacement).
- Manual annotations default to `reviewed` because a human created and typed
  them; OCR-generated annotations (Phase 03) will always start as `proposed`.
- Annotation IDs (`ann-000001`, …) are project-scoped and stable across
  deletes; internal UUIDs are used for API addressing.