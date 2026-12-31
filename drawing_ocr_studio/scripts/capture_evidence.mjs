/**
 * End-to-end UI evidence capture for Studio Phase 01-03.
 *
 * Drives a real headless browser against the running server
 * (default http://127.0.0.1:8080) and writes screenshots + a JSON
 * verification summary into ../evidence/.
 *
 * Phase 03 sections (11-14) run real GPU auto-annotation on
 * pile_layout.png; steps 1-10 cover the Phase 01-02 annotation flow.
 *
 * Usage (from drawing_ocr_studio/):
 *   frontend/node_modules/.bin/... or:
 *   node scripts/capture_evidence.mjs [--url http://127.0.0.1:8080]
 */
import { chromium } from '../frontend/node_modules/playwright-core/index.mjs'
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)))
const EVIDENCE = join(ROOT, 'evidence')
mkdirSync(EVIDENCE, { recursive: true })

const args = process.argv.slice(2)
const urlIdx = args.indexOf('--url')
const BASE = urlIdx >= 0 ? args[urlIdx + 1] : 'http://127.0.0.1:8080'

const CHROME_CANDIDATES = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
]

const results = []
function check(name, ok, detail = '') {
  results.push({ name, ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`)
  if (!ok) process.exitCode = 1
}

async function findChrome() {
  const { existsSync } = await import('node:fs')
  for (const p of CHROME_CANDIDATES) if (existsSync(p)) return p
  throw new Error('No Chrome/Edge executable found')
}

/** Image-space -> page-space using the stage fit transform (padding 24). */
function pagePoint(rect, imgW, imgH, ix, iy) {
  const scale = Math.min((rect.width - 48) / imgW, (rect.height - 48) / imgH)
  const ox = (rect.width - imgW * scale) / 2
  const oy = (rect.height - imgH * scale) / 2
  return { x: rect.x + ox + ix * scale, y: rect.y + oy + iy * scale, scale }
}

/** Wait until the store selects the freshly created (unsaved) annotation. */
async function waitSelectedNew(page) {
  await page.waitForFunction(
    () => {
      const s = window.__studioStores.annotation.getState()
      return typeof s.selectedId === 'string' && s.selectedId.startsWith('local-')
    },
    { timeout: 5000 }
  )
}

/** Wait for an OCR job to reach a terminal state (id must differ from prevId). */
async function waitJobSettled(page, prevId = null, timeout = 240000) {
  await page.waitForFunction(
    (prev) => {
      const j = window.__studioStores.ocr?.getState().job
      return (
        j &&
        j.id !== prev &&
        ['completed', 'cancelled', 'failed'].includes(j.status)
      )
    },
    prevId,
    { timeout }
  )
  return page.evaluate(() => window.__studioStores.ocr.getState().job)
}

/** Wait for one annotation's field to reach a value in the store. */
async function waitAnnField(page, id, field, value, timeout = 20000) {
  return page
    .waitForFunction(
      ({ id, field, value }) => {
        const a = window.__studioStores.annotation
          .getState()
          .annotations.find((x) => x.annotation_id === id)
        return !!a && a[field] === value
      },
      { id, field, value },
      { timeout }
    )
    .then(() => true)
    .catch(() => false)
}

async function main() {
  const executablePath = await findChrome()
  const browser = await chromium.launch({ executablePath, headless: true })
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 } })
  page.on('pageerror', (e) => console.log('PAGE ERROR:', e.message))

  // ---- 1. Projects page -------------------------------------------------
  await page.goto(BASE + '/', { waitUntil: 'networkidle' })
  await page.waitForSelector('.project-table tbody tr', { timeout: 10000 })
  await page.screenshot({ path: join(EVIDENCE, '01_projects_page.png') })
  check('projects page lists projects', true)

  // ---- 2. Open workspace, select drawing_002 ---------------------------
  await page.click('.project-table tbody tr:first-child .link-btn')
  await page.waitForSelector('.img-row', { timeout: 10000 })
  await page.click('.img-row:has-text("drawing_002.png")')
  await page.waitForSelector('.stage-container canvas', { timeout: 15000 })
  await page.waitForTimeout(600)

  const canvas = await page.locator('.stage-container canvas').first().boundingBox()
  check('canvas mounted', !!canvas, canvas ? `${Math.round(canvas.width)}x${Math.round(canvas.height)}` : '')

  const baseCount = await page.evaluate(
    () => window.__studioStores.annotation.getState().annotations.length
  )
  const exportBase = await page.evaluate(async (base) => {
    const r = await fetch(
      base + '/api/projects/' + window.__studioStores.workspace.getState().project.id + '/export/master_annotations.json'
    )
    const doc = await r.json()
    return doc.images.reduce((n, im) => n + im.annotations.length, 0)
  }, BASE)

  // ---- 3. Select an existing annotation (inspector + crop preview) -----
  // ann-000002 ("Pile cap 3000") spans image bbox [120,240]-[460,280].
  const img = { w: 4123, h: 1998 }
  let pt = pagePoint(canvas, img.w, img.h, 290, 260)
  await page.mouse.click(pt.x, pt.y)
  await page.waitForTimeout(400)
  const inspectorVisible = await page.isVisible('.transcription-input')
  check('clicking polygon selects annotation & opens inspector', inspectorVisible)
  const cropImg = await page.locator('.crop-preview img').count()
  check('rectified crop preview rendered', cropImg > 0)
  await page.screenshot({ path: join(EVIDENCE, '02_annotation_selected_crop.png') })

  // ---- 4. Zoom via mouse wheel, check status bar -----------------------
  const zoomBefore = await page.textContent('.status-bar')
  await page.mouse.move(canvas.x + canvas.width / 2, canvas.y + canvas.height / 2)
  await page.mouse.wheel(0, -240)
  await page.waitForTimeout(300)
  const zoomAfter = await page.textContent('.status-bar')
  check('mouse wheel zoom changes zoom readout', zoomBefore !== zoomAfter)
  await page.keyboard.press('Escape')

  // ---- 5. Draw a rectangle with the R tool -----------------------------
  // Reset the view to fit so image-space math below is exact.
  await page.click('button[title="Fit image to viewport"]')
  await page.waitForTimeout(300)
  await page.keyboard.press('r')
  let a = pagePoint(canvas, img.w, img.h, 1500, 600)
  let b = pagePoint(canvas, img.w, img.h, 1900, 660)
  await page.mouse.move(a.x, a.y)
  await page.mouse.down()
  await page.mouse.move(b.x, b.y, { steps: 8 })
  await page.mouse.up()
  await page.waitForTimeout(400)
  const annCountAfterRect = await page.evaluate(
    () => window.__studioStores.annotation.getState().annotations.length
  )
  check('rectangle tool created an annotation', annCountAfterRect === baseCount + 1, `count=${annCountAfterRect}`)

  // ---- 6. Type transcription (unicode) ---------------------------------
  await waitSelectedNew(page)
  await page.fill('.transcription-input', 'MốiThen-Δ 3000 (verify)')
  await page.waitForTimeout(1400) // autosave debounce
  const saveState = await page.textContent('.status-bar')
  check('autosave reached saved state', saveState.includes('Saved'), saveState.trim().slice(-40))

  // Regression: editing the selected annotation AFTER its id was swapped
  // by autosave must still persist.
  await page.fill('.transcription-input', 'MốiThen-Δ 3000 (verify) (rev2)')
  await page.waitForTimeout(1500)
  const rev2Persisted = await page.evaluate(async (base) => {
    const pid = window.__studioStores.workspace.getState().project.id
    const r = await fetch(base + '/api/projects/' + pid + '/export/master_annotations.json')
    const doc = await r.json()
    const img = doc.images.find((i) => i.image_path.includes('drawing_002'))
    return img.annotations.some((a) => a.transcription.endsWith('(rev2)'))
  }, BASE)
  check('post-save edits persist on selected annotation', rev2Persisted)

  // ---- 7. Polygon tool: 4 clicks + Enter to close ----------------------
  // Blur the transcription field first so canvas shortcuts apply.
  await page.evaluate(() => (document.activeElement instanceof HTMLElement) && document.activeElement.blur())
  await page.keyboard.press('p')
  const pts = [
    [2600, 1500],
    [3100, 1500],
    [3100, 1560],
    [2600, 1560],
  ]
  for (const [ix, iy] of pts) {
    const p = pagePoint(canvas, img.w, img.h, ix, iy)
    await page.mouse.click(p.x, p.y)
    await page.waitForTimeout(120)
  }
  await page.keyboard.press('Enter') // closes draft (stage capture handler)
  await waitSelectedNew(page)
  await page.waitForTimeout(400)
  await page.fill('.transcription-input', 'Polygon-Δ test')
  await page.waitForTimeout(1400)
  const annCountAfterPoly = await page.evaluate(
    () => window.__studioStores.annotation.getState().annotations.length
  )
  check('polygon tool created an annotation', annCountAfterPoly === baseCount + 2, `count=${annCountAfterPoly}`)
  await page.screenshot({ path: join(EVIDENCE, '03_workspace_polygon_transcription.png') })

  // ---- 8. Undo / redo ---------------------------------------------------
  await page.evaluate(() => (document.activeElement instanceof HTMLElement) && document.activeElement.blur())
  await page.keyboard.press('Control+z')
  await page.waitForTimeout(200)
  const afterUndo = await page.evaluate(
    () => window.__studioStores.annotation.getState().annotations.length
  )
  await page.keyboard.press('Control+Shift+z')
  await page.waitForTimeout(200)
  const afterRedo = await page.evaluate(
    () => window.__studioStores.annotation.getState().annotations.length
  )
  check('undo removes last annotation', afterUndo === baseCount + 1, `count=${afterUndo}`)
  check('redo restores it', afterRedo === baseCount + 2, `count=${afterRedo}`)
  await page.waitForTimeout(1200)

  // ---- 9. Close & reopen: persistence ----------------------------------
  await page.reload({ waitUntil: 'networkidle' })
  await page.waitForSelector('.img-row', { timeout: 10000 })
  await page.click('.img-row:has-text("drawing_002.png")')
  await page.waitForSelector('.stage-container canvas', { timeout: 15000 })
  await page.waitForTimeout(800)
  const reloaded = await page.evaluate(
    () => window.__studioStores.annotation.getState().annotations.length
  )
  check('annotations persist across app restart', reloaded === baseCount + 2, `count=${reloaded}`)

  // ---- 10. Master JSON export ------------------------------------------
  const exportRes = await page.evaluate(async (base) => {
    const r = await fetch(base + '/api/projects/' + window.__studioStores.workspace.getState().project.id + '/export/master_annotations.json')
    return r.json()
  }, BASE)
  const totalAnns = exportRes.images.reduce((n, im) => n + im.annotations.length, 0)
  check(
    'master annotation JSON export contains all data',
    exportRes.schema_version === '2.0' && totalAnns === exportBase + 2,
    `images=${exportRes.images.length} annotations=${totalAnns} (base=${exportBase})`
  )
  writeFileSync(
    join(EVIDENCE, 'master_annotations_export.json'),
    JSON.stringify(exportRes, null, 2)
  )
  await page.screenshot({ path: join(EVIDENCE, '04_after_restart.png') })

  // ================= Phase 03: OCR auto-annotation & review ==============

  // ---- 11. Auto OCR panel + capabilities --------------------------------
  await page.click('.tab:has-text("Auto OCR")')
  await page.waitForSelector('.mode-option input', { timeout: 10000 })
  await page.waitForFunction(
    () => window.__studioStores.ocr?.getState().capabilities !== null,
    { timeout: 30000 }
  )
  const caps = await page.evaluate(
    () => window.__studioStores.ocr.getState().capabilities
  )
  check(
    'OCR capabilities loaded',
    !!caps,
    caps ? `ready=${caps.ready} modes=${JSON.stringify(caps.modes)}` : ''
  )
  await page.screenshot({ path: join(EVIDENCE, '05_auto_ocr_panel.png') })

  // ---- 12. Real auto-annotate on pile_layout.png (GPU worker) -----------
  await page.click('.img-row:has-text("pile_layout.png")')
  await page.waitForSelector('.stage-container canvas', { timeout: 15000 })
  await page.waitForTimeout(600)
  const pileReady = await page
    .locator('.mode-option input[value="det_paddle"]')
    .isEnabled()
  check('det_paddle mode available', pileReady)

  let ocrAnnIds = []
  if (pileReady) {
    await page.locator('.mode-option input[value="det_paddle"]').check()
    await page.click('button:has-text("Start auto-annotation")')
    const job1 = await waitJobSettled(page, null)
    check(
      'auto-annotate job completed',
      job1.status === 'completed',
      `detections=${job1.detections_count} proposed=${job1.proposed_count} dupes=${job1.duplicates_skipped} reviewed-untouched=${job1.reviewed_untouched}`
    )
    await page.waitForTimeout(800)
    await page.screenshot({ path: join(EVIDENCE, '06_auto_annotate_done.png') })

    // Re-run: every detection must be skipped as a duplicate of run 1.
    await page.click('button:has-text("Start auto-annotation")')
    const job2 = await waitJobSettled(page, job1.id)
    check(
      're-run skips all duplicates',
      job2.status === 'completed' &&
        job2.proposed_count === 0 &&
        job2.duplicates_skipped > 0,
      `proposed=${job2.proposed_count} dupes=${job2.duplicates_skipped}`
    )

    await page
      .waitForFunction(
        () =>
          window.__studioStores.annotation
            .getState()
            .annotations.some((a) => a.source === 'ocr'),
        { timeout: 30000 }
      )
      .catch(() => {})
    ocrAnnIds = await page.evaluate(() =>
      window.__studioStores.annotation
        .getState()
        .annotations.filter((a) => a.source === 'ocr')
        .map((a) => a.annotation_id)
    )
    check(
      'OCR proposals added to annotation store',
      ocrAnnIds.length >= job1.proposed_count,
      `ocr anns=${ocrAnnIds.length} (job proposed=${job1.proposed_count})`
    )
  }

  // ---- 13. Review panel + completion guard -------------------------------
  await page.click('.tab:has-text("Review")')
  await page.waitForSelector('.count-grid', { timeout: 10000 })
  const summary = await page.evaluate(
    () => window.__studioStores.ocr.getState().summary
  )
  check(
    'review summary loaded',
    !!summary && summary.total_annotations > 0,
    summary
      ? `state=${summary.review_state} geometry=${JSON.stringify(summary.geometry)}`
      : ''
  )
  await page.screenshot({ path: join(EVIDENCE, '07_review_panel.png') })

  if (summary && summary.unresolved_geometry.length > 0) {
    page.once('dialog', (d) => d.accept())
    await page.click('button:has-text("Complete geometry")')
    await page.waitForSelector('.error-banner', { timeout: 15000 })
    const errText = (await page.textContent('.error-banner')) || ''
    check(
      'geometry completion blocked while unresolved',
      /unresolved|pending/i.test(errText),
      errText.slice(0, 90)
    )
  }

  // ---- 14. Inspector: provenance, accept geometry, U shortcut ------------
  if (ocrAnnIds.length > 0) {
    const targetId = ocrAnnIds[0]
    await page.evaluate(
      (id) => window.__studioStores.annotation.getState().select(id),
      targetId
    )
    await page.click('.tab:has-text("Inspect")')
    await page.waitForSelector('.status-chip-proposed', { timeout: 10000 })
    const prov = await page.evaluate((id) => {
      const a = window.__studioStores.annotation
        .getState()
        .annotations.find((x) => x.annotation_id === id)
      return a ? a.provenance : null
    }, targetId)
    check(
      'OCR annotation carries provenance',
      !!(prov && (prov.detector || prov.job_id)),
      prov ? JSON.stringify(prov).slice(0, 110) : ''
    )
    await page.screenshot({
      path: join(EVIDENCE, '08_inspector_ocr_annotation.png'),
    })

    await page
      .getByRole('button', { name: 'Accept', exact: true })
      .click()
    const accepted = await waitAnnField(page, targetId, 'geometry_status', 'reviewed')
    check('accept geometry marks annotation reviewed', accepted)

    // U shortcut -> mark transcription unreadable.
    await page.evaluate(
      () =>
        document.activeElement instanceof HTMLElement &&
        document.activeElement.blur()
    )
    await page.keyboard.press('u')
    const unreadable = await waitAnnField(
      page,
      targetId,
      'transcription_status',
      'unreadable'
    )
    check('U shortcut marks transcription unreadable', unreadable)
    await page.screenshot({ path: join(EVIDENCE, '09_review_actions.png') })
  }

  await browser.close()

  const failed = results.filter((r) => !r.ok)
  writeFileSync(
    join(EVIDENCE, 'evidence_summary.json'),
    JSON.stringify({ generated_at: new Date().toISOString(), base: BASE, results }, null, 2)
  )
  console.log(`\n${results.length - failed.length}/${results.length} checks passed.`)
  if (failed.length) process.exitCode = 1
}

main().catch((e) => {
  console.error(e)
  process.exit(1)
})