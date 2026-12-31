/**
 * Phase 04 evidence capture: Dataset Builder UI + export integrity.
 *
 * Runs against the EVIDENCE server — a copy of the real workspace started
 * with STUDIO_PORT=8092 STUDIO_WORKSPACE=... (see session notes). The real
 * project is exported read-only-from-copy; the synthetic PHASE04-EVIDENCE
 * project (created by scripts/phase04_evidence_setup.py) exercises DET+REC
 * mechanics, exclusions, versioning and immutability.
 *
 * Usage (from drawing_ocr_studio/):
 *   node scripts/capture_evidence_phase04.mjs [--url http://127.0.0.1:8092]
 */
import { chromium } from '../frontend/node_modules/playwright-core/index.mjs'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)))
const EVIDENCE = join(ROOT, 'evidence')
mkdirSync(EVIDENCE, { recursive: true })

const args = process.argv.slice(2)
const urlIdx = args.indexOf('--url')
const BASE = urlIdx >= 0 ? args[urlIdx + 1] : 'http://127.0.0.1:8092'
const IDS_PATH = join(ROOT, '..', '.opencode', 'tmp', 'phase04_evidence_ids.json')

const CHROME_CANDIDATES = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
]

const results = []
function check(name, ok, detail = '') {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : '[REDACTED:password]'}  ${name}${detail ? ` — ${detail}` : ''}`)
  if (!ok) process.exitCode = 1
}

async function findChrome() {
  for (const p of CHROME_CANDIDATES) if (existsSync(p)) return p
  throw new Error('No Chrome/Edge executable found')
}

async function api(path, init) {
  const res = await fetch(BASE + path, init)
  const text = await res.text()
  let body = null
  try { body = JSON.parse(text) } catch { body = text }
  return { status: res.status, body }
}

async function postJson(path, payload) {
  return api(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

async function readVersionFile(datasetId, version, rel) {
  const res = await fetch(
    `${BASE}/api/datasets/${datasetId}/versions/${encodeURIComponent(version)}/files?rel=${encodeURIComponent(rel)}`)
  if (!res.ok) return null
  return res.text()
}

function recLabelsOf(datasetId, version) {
  return Promise.all(['train', 'val', 'test'].map(async (s) => {
    const t = await readVersionFile(datasetId, version, `rec/${s}.txt`)
    return t || ''
  })).then((parts) => parts.join('\n'))
}

function detLineCount(datasetId, version) {
  return Promise.all(['train', 'val', 'test'].map(async (s) => {
    const t = await readVersionFile(datasetId, version, `det/${s}.txt`)
    return (t || '').split('\n').filter((l) => l.trim()).length
  })).then((counts) => counts.reduce((a, b) => a + b, 0))
}

async function waitForDatasetJobDone(page, prevId = null, timeout = 600000) {
  await page.waitForFunction((prev) => {
    const j = window.__studioStores?.dataset?.getState?.().job
    return !!j && j.id !== prev && ['completed', 'failed', 'cancelled'].includes(j.status)
  }, prevId, { timeout })
  return page.evaluate(() => window.__studioStores.dataset.getState().job)
}

async function waitForApiJobDone(jobId, timeoutMs = 600000) {
  const t0 = Date.now()
  while (Date.now() - t0 < timeoutMs) {
    const { body } = await api(`/api/datasets/jobs/${jobId}`)
    if (['completed', 'failed', 'cancelled'].includes(body.status)) return body
    await new Promise((r) => setTimeout(r, 800))
  }
  throw new Error(`job ${jobId} did not finish in time`)
}

async function main() {
  const ids = JSON.parse(readFileSync(IDS_PATH, 'utf-8'))
  const executablePath = await findChrome()
  const browser = await chromium.launch({ executablePath, headless: true })
  const page = await browser.newPage({ viewport: { width: 1600, height: 950 } })
  page.on('pageerror', (e) => console.log('PAGE ERROR:', e.message))

  // ---- 1. Dataset Builder page renders -------------------------------
  await page.goto(BASE + '/datasets', { waitUntil: 'networkidle' })
  await page.waitForSelector('.dataset-page', { timeout: 10000 })
  await page.waitForSelector('.project-check-list label', { timeout: 10000 })
  await page.screenshot({ path: join(EVIDENCE, '10_dataset_builder.png'), fullPage: true })
  check('dataset builder page renders', true)

  const projects = (await api('/api/projects')).body
  const real = projects.find((p) => p.name.includes('Pile Layout'))
  const synth = projects.find((p) => p.id === ids.pid)
  check('source projects listed', !!real && !!synth,
    `real=${real?.name} synth=${synth?.name}`)

  // ---- 2. real project readiness summary ------------------------------
  const realLabel = page.locator('.project-check-list label', { hasText: real.name })
  await realLabel.locator('input').check()
  await page.waitForSelector('.summary-card', { timeout: 60000 })
  await page.waitForTimeout(400)
  await page.screenshot({ path: join(EVIDENCE, '11_readiness_summary.png'), fullPage: true })
  const summary = (await api(`/api/projects/${real.id}/dataset-summary`)).body
  check('readiness summary loaded', summary.total_drawings === 2,
    `drawings=${summary.total_drawings} rec-eligible=${summary.eligible_recognition_samples} ` +
    `geom-complete=${summary.geometry_complete_drawings}`)
  check('real data: REC eligible > 0', summary.eligible_recognition_samples > 0,
    `${summary.eligible_recognition_samples} samples`)
  check('real data: DET blocked (no geometry-complete)',
    summary.geometry_complete_drawings === 0,
    'images await explicit geometry-complete confirmation (spec §6)')

  // ---- 3. validate -----------------------------------------------------
  await page.click('button:has-text("Validate")')
  await page.waitForSelector('.result-block', { timeout: 120000 })
  await page.waitForTimeout(300)
  await page.screenshot({ path: join(EVIDENCE, '12_validation.png'), fullPage: true })
  const validation = (await postJson('/api/datasets/validate', {
    project_ids: [real.id], types: ['det', 'rec'],
    split_strategy: 'drawing_group', seed: 42,
  })).body
  check('validation passes with warnings (0 blocking)',
    validation.status === 'validation_passed_with_warnings' &&
    validation.blocking_errors.length === 0,
    `status=${validation.status} warnings=${validation.warnings.length}`)

  // ---- 4. preview split --------------------------------------------------
  await page.click('button:has-text("Preview split")')
  await page.waitForTimeout(2500)
  await page.screenshot({ path: join(EVIDENCE, '13_split_preview.png'), fullPage: true })
  const plan = (await postJson('/api/datasets/preview-split', {
    project_ids: [real.id], split_strategy: 'drawing_group',
    seed: 42, ratios: { train: 0.7, val: 0.15, test: 0.15 },
  })).body
  const assigned = Object.keys(plan.assignments).length
  check('split preview assigns every image once', assigned === 2 &&
    plan.leakage_errors.length === 0,
    `assigned=${assigned} ratios=${JSON.stringify(plan.achieved_ratios)}`)

  // ---- 5. real export (REC-centric; DET correctly empty) -----------------
  await page.fill('input[placeholder*="Dataset name"]', 'studio-demo-evidence')
  await page.fill('input[placeholder*="Version"]', 'v1')
  await page.click('button:has-text("Export dataset")')
  const realJob = await waitForDatasetJobDone(page)
  await page.waitForTimeout(300)
  await page.screenshot({ path: join(EVIDENCE, '14_export_job_real.png'), fullPage: true })
  check('real export job completed', realJob.status === 'completed',
    realJob.error || realJob.progress_message)

  if (realJob.status === 'completed') {
    const dsId = realJob.dataset_id
    const rep = (await api(`/api/datasets/${dsId}/versions/v1/export-report`)).body
    check('real export integrity ok', rep.integrity?.ok === true,
      JSON.stringify(rep.integrity?.failed_checks || []))
    check('real export paddlex compatibility recorded',
      ['passed', 'pending'].includes(rep.paddlex_compatibility?.status),
      `${rep.paddlex_compatibility?.status}: ${String(rep.paddlex_compatibility?.detail || '').slice(0, 120)}`)
    const recLabels = await recLabelsOf(dsId, 'v1')
    const recLines = recLabels.split('\n').filter((l) => l.trim()).length
    check('real export REC lines > 0', recLines > 0, `${recLines} lines`)
    const detLines = await detLineCount(dsId, 'v1')
    check('real export DET empty (geometry not confirmed)', detLines === 0,
      `${detLines} lines`)
    const vrep = (await api(`/api/datasets/${dsId}/versions/v1/validation-report`)).body
    const reasons = (vrep.excluded_images || []).map((e) => e.reason)
    check('real exclusions cite geometry-complete',
      reasons.includes('image_not_geometry_complete'), JSON.stringify(reasons))
    const stats = (await api(`/api/datasets/${dsId}/versions/v1/statistics`)).body
    check('statistics published', !!stats && Object.keys(stats).length > 0,
      JSON.stringify(stats.counts?.rec || stats).slice(0, 140))
    const checksums = await readVersionFile(dsId, 'v1', 'checksums.json')
    check('checksums.json published', !!checksums && checksums.length > 10)
    const manifest = JSON.parse(await readVersionFile(dsId, 'v1', 'manifest.json') || '{}')
    check('manifest records source + config',
      manifest.dataset_name === 'studio-demo-evidence' &&
      Array.isArray(manifest.source_project_ids) && !!manifest.label_format_version,
      `label_format=${manifest.label_format_version} model_family=${manifest.model_family}`)
    // sample labels for the report
    const sampleRec = recLabels.split('\n').filter((l) => l.trim()).slice(0, 3)
    writeFileSync(join(EVIDENCE, 'phase04_real_export_sample.txt'),
      `dataset: ${dsId} v1\nrec lines: ${recLines}\ndet lines: ${detLines}\n` +
      `integrity ok: ${rep.integrity?.ok}\npaddlex: ${rep.paddlex_compatibility?.status}\n` +
      `sample rec labels:\n${sampleRec.join('\n')}\n`, 'utf-8')
  }

  // ---- 6. deselect real, select synthetic, export -----------------------
  await realLabel.locator('input').uncheck()
  const synthLabel = page.locator('.project-check-list label', { hasText: 'PHASE04-EVIDENCE' })
  await synthLabel.locator('input').check()
  await page.waitForTimeout(1500)
  await page.fill('input[placeholder*="Dataset name"]', 'phase04-evidence-test')
  await page.fill('input[placeholder*="Version"]', 'v1')
  await page.click('button:has-text("Export dataset")')
  const synthJob = await waitForDatasetJobDone(page, realJob.id)
  await page.waitForTimeout(300)
  await page.screenshot({ path: join(EVIDENCE, '15_export_job_synthetic.png'), fullPage: true })
  check('synthetic export job completed', synthJob.status === 'completed',
    synthJob.error || synthJob.progress_message)

  let synthDsId = null
  if (synthJob.status === 'completed') {
    synthDsId = synthJob.dataset_id
    const rep = (await api(`/api/datasets/${synthDsId}/versions/v1/export-report`)).body
    check('synthetic export integrity ok', rep.integrity?.ok === true,
      JSON.stringify(rep.integrity?.failed_checks || []))
    check('synthetic paddlex compatibility',
      ['passed', 'pending'].includes(rep.paddlex_compatibility?.status),
      `${rep.paddlex_compatibility?.status}: ${String(rep.paddlex_compatibility?.detail || '').slice(0, 160)}`)
    const detLines = await detLineCount(synthDsId, 'v1')
    check('synthetic DET lines > 0 (2 geometry-complete images)', detLines >= 2,
      `${detLines} det lines`)
    const recLabels = await recLabelsOf(synthDsId, 'v1')
    const recLines = recLabels.split('\n').filter((l) => l.trim()).length
    check('synthetic REC lines == 3 (a1, b1, c1)', recLines === 3,
      `${recLines} lines`)
    check('REC labels verbatim (D1-100, PILE-2026, ABC-1)',
      recLabels.includes('D1-100') && recLabels.includes('PILE-2026') &&
      recLabels.includes('ABC-1'))
    check('ignored/rejected excluded from REC',
      !recLabels.includes('IGN') && !recLabels.includes('Ø600') && !recLabels.includes('X\t'))
    const vrep = (await api(`/api/datasets/${synthDsId}/versions/v1/validation-report`)).body
    const annReasons = (vrep.excluded_annotations || []).map((e) => e.reason)
    check('excluded annotations carry machine reasons',
      annReasons.includes('annotation_rejected') && annReasons.includes('annotation_ignored'),
      JSON.stringify(annReasons))
    // DET label format sample
    const detTrain = await readVersionFile(synthDsId, 'v1', 'det/train.txt') ||
      await readVersionFile(synthDsId, 'v1', 'det/val.txt') || ''
    const firstDet = detTrain.split('\n').find((l) => l.trim())
    let detOk = false
    try {
      const [rel, label] = firstDet.split('\t')
      const entries = JSON.parse(label)
      detOk = Array.isArray(entries) && entries.every((e) =>
        typeof e.transcription === 'string' && Array.isArray(e.points) &&
        e.points.length >= 3 && e.points[0].length === 2) && !!rel
    } catch { detOk = false }
    check('DET label format = path<TAB>JSON[{transcription,points}]', detOk,
      (firstDet || '').slice(0, 100))
    writeFileSync(join(EVIDENCE, 'phase04_synthetic_export_sample.txt'),
      `dataset: ${synthDsId} v1\ndet lines: ${detLines}\nrec lines: ${recLines}\n` +
      `integrity ok: ${rep.integrity?.ok}\npaddlex: ${rep.paddlex_compatibility?.status}\n` +
      `first det line:\n${firstDet}\n\nrec labels:\n${recLabels}\n`, 'utf-8')
  }

  // ---- 7. dictionary compatibility (unsupported Ø) ----------------------
  const compat = (await api(`/api/datasets/dictionary/compatibility?project_id=${ids.pid}`)).body
  check('dictionary flags unsupported Ø', 'Ø' in (compat.unsupported_characters || {}),
    `coverage=${compat.coverage_percent}% unsupported=${Object.keys(compat.unsupported_characters || {}).join('')}`)
  check('proposed extension is append-only proposal',
    compat.proposed_extension_is_append_only === true &&
    compat.using_pretrained === true)

  // ---- 8. version collision → 409 ---------------------------------------
  const collision = await postJson('/api/datasets/export', {
    dataset_name: 'phase04-evidence-test', version: 'v1',
    project_ids: [ids.pid], types: ['det', 'rec'],
    split_strategy: 'drawing_group', seed: 42,
  })
  check('re-export same version → 409', collision.status === 409,
    String(collision.body?.detail || '').slice(0, 80))

  // ---- 9. immutability across versions ----------------------------------
  await postJson(`/api/annotations/${ids.c1}/review`,
    { action: 'set_transcription', transcription: 'ABC-2' })
  const v2Submit = await postJson('/api/datasets/export', {
    dataset_name: 'phase04-evidence-test', version: 'v2',
    project_ids: [ids.pid], types: ['det', 'rec'],
    split_strategy: 'drawing_group', seed: 42,
  })
  check('v2 export accepted', v2Submit.status === 200, JSON.stringify(v2Submit.body).slice(0, 100))
  if (v2Submit.status === 200 && synthDsId) {
    const v2Job = await waitForApiJobDone(v2Submit.body.job_id)
    check('v2 job completed', v2Job.status === 'completed', v2Job.error || '')
    const labels1 = await recLabelsOf(synthDsId, 'v1')
    const labels2 = await recLabelsOf(synthDsId, 'v2')
    check('v1 frozen: still ABC-1, no ABC-2',
      labels1.includes('ABC-1') && !labels1.includes('ABC-2'))
    check('v2 carries edited label ABC-2', labels2.includes('ABC-2') && !labels2.includes('ABC-1'))
  }

  // ---- 10. history + previews viewer ------------------------------------
  await page.reload({ waitUntil: 'networkidle' })
  await page.waitForSelector('.dataset-row', { timeout: 10000 })
  if (synthDsId) {
    const chip = page.locator('.dataset-row', { hasText: 'phase04-evidence-test' })
      .locator('.chip-btn', { hasText: 'v1' })
    await chip.click()
    await page.waitForSelector('.report-json', { timeout: 30000 })
    await page.waitForTimeout(1200)
    await page.screenshot({ path: join(EVIDENCE, '16_history_previews.png'), fullPage: true })
    const thumbs = await page.locator('.preview-thumb img').count()
    check('history shows statistics + preview images', thumbs > 0, `${thumbs} previews`)
  }
  check('dataset history lists both datasets',
    (await page.locator('.dataset-row').count()) >= 2)

  await browser.close()

  const passed = results.filter((r) => r.ok).length
  writeFileSync(join(EVIDENCE, 'evidence_summary_phase04.json'),
    JSON.stringify({ base: BASE, passed, total: results.length, results }, null, 2),
    'utf-8')
  console.log(`\n${passed}/${results.length} checks passed`)
}

main().catch((e) => { console.error(e); process.exit(1) })