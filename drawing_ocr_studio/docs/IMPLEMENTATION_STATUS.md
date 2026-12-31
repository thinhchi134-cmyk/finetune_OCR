# Implementation Status — Drawing OCR Training Studio

Cập nhật: 2026-12-30. Spec Phase 05 (RECONSTRUCTION): `docs/specs/PHASE_05.md`.
Quyết định thiết kế: `docs/DECISIONS.md`. Evidence: `docs/evidence/`, `evidence/`.

## Trạng thái theo phase

| Phase | Phạm vi | Trạng thái | Ghi chú |
|---|---|---|---|
| 01 | Nền tảng app: projects, import ảnh (SHA256, nguyên phân giải), SQLite, API, UI khung | ✅ Complete | 2026-12-24 evidence trong `evidence/` |
| 02 | Annotation workspace: Konva canvas, rect/polygon, undo/redo, autosave, inspector, export master annotations v1.0 | ✅ Complete | toạ độ gốc bất biến, coordinate tests |
| 03 | Auto-annotation & review: worker GPU riêng (PP-OCRv5_server_det+rec, Tesseract fallback), proposals `proposed`, gates geometry/transcription | ✅ Complete | không sửa ảnh gốc |
| 04 | Dataset validation & export: readiness, blocking errors, splits seeded leakage-checked, export immutable PaddleOCR layout, checksums, re-verify | ✅ Complete | Dataset Builder `/datasets` |
| 05A | Training environment probe, base model (SHA256 verify), sinh config từ base official + whitelist | ✅ Complete | base ckpt `PP-OCRv5_server_det_pretrained.pdparams` (105,414,497 B, sha256 2802f7d4…) |
| 05B | Smoke train GPU thật batch 1/2/4 (synthetic) | ✅ Complete | exit 0 cả 3; peak 4518/5537/7872 MiB → safe batch ≤ 2 @ 8 GB; evidence `workspace/training_runs/_smoke_05b_batch*/` |
| 05C | Training persistence + orchestration + API + Training page | ✅ Software-complete + smoke-complete | 23 test mới; E2E qua UI 2026-12-30 (`docs/evidence/phase_05c/`) |
| 05D | Export inference model + verify bằng infer_det.py trên fixtures | ✅ Software-complete + smoke-complete | E2E: inference.pdiparams + pred.txt toạ độ gốc + overlay + report OK |
| 06A | Official evaluator integration: contracts, matching adapter, eligibility, models registry, parity script | ✅ Complete | `backend/evaluation/` + 30 test; parity 10/10 fixture OK (D6-1, D6-2) |
| 06B | Controlled inference worker (subprocess global python) | ✅ Software-complete + self-test | `scripts/phase06_eval_worker.py`; self-test synthetic 4 ảnh + smoke TEST-ONLY: complete=True, parity OK |
| 06C | Error analysis: diagnostics, overlays 01–06, contact sheets, stratified, resolution benchmark | ✅ Software-complete + self-test | cùng worker; resolution benchmark 960+native OK |
| 06D | Evaluation persistence + orchestration + API + frontend `/evaluation` | ✅ Software-complete | 11 test mới (fake worker, không paddle/GPU); backend 124 passed; build+vitest OK (D6-8…D6-12) |
| 06E | End-to-end verification qua UI + hard-case export + docs | ✅ Complete | 4 run qua UI GPU thật (2 completed / 1 cancelled / 1 failed giữ lại); integrity sha256 OK; evidence `docs/evidence/phase_06/` + `docs/PHASE_06_FINAL_REPORT.md` |
| 06F | Pre-training stabilization: det-only export, dictionary route, full-resume semantics, parity mở rộng, error-explorer TP/FP/FN, hard-case dedup, benchmark fields | ✅ Complete | 9/9 mục; backend 133 passed + slow lifecycle passed; Run E E2E; DECISIONS D6-16…D6-21 |
| 07+ | Model registry, dictionary training strategy | ⏸ Chưa bắt đầu | dừng sau 06F stabilization chờ training data do người review + nghiệm thu |

## Kiểm chứng gần nhất (2026-12-30)

- Backend: `pytest tests -q` → **83 passed, 2 deselected (slow)**.
- Frontend: `npm run build` (tsc -b && vite build) OK; `vitest` → **14 passed**.
- E2E smoke qua Studio UI (workspace cô lập `workspace_e2e/`, port 8081, GPU RTX A1000 thật,
  paddle 3.2.2, PaddleOCR v3.8.0@5cf92330):
  1. Preflight PASS 9/9 mục;
  2. Smoke run `smoke_20261230_112100_088739` **completed** 8.6 s (epoch 1/1, step 5,
     loss 7.7419, hmean 0 — đúng kỳ vọng synthetic, GPU peak 2605 MiB, 4 checkpoints,
     best = best_accuracy.pdparams);
  3. Export 05D **OK**: inference.pdiparams/json/yml + pred.txt (polygon toạ độ gốc,
     2/3 fixture có box) + overlay PNG + export_report.json (sha256 ckpt f99d8695…) + TEST_ONLY.txt.
  - Bug tìm thấy và sửa trong E2E: key `-o global.…` phải là `Global.…` (case-sensitive)
    trong lệnh export_model.py/infer_det.py — xem DECISIONS.md.
- Screenshot toàn flow nằm trong phiên làm việc 2026-12-30; JSON/log/artifacts:
  `docs/evidence/phase_05c/`.

## Việc còn lại (chưa làm, có chủ đích)

- **Real fine-tuning**: blocked by design — cần (1) geometry review hoàn tất trên dataset,
  (2) export DET immutable + validation không blocking errors, (3) authorization rõ ràng
  từ user. Cổng đã cài trong orchestrator + UI; chưa có dataset nào đủ điều kiện.
- **Phase 06D**: ✅ xong (orchestrator + prepare-export cache + OCR GPU gate + API
  `/api/evaluation/*` + frontend `/evaluation`). **Phase 06E**: ✅ xong — E2E qua UI với
  model pretrained thật (prepare-export exercised) + fixture synthetic GT, 4 run,
  evidence `docs/evidence/phase_06/` + báo cáo cuối `docs/PHASE_06_FINAL_REPORT.md`.
  **Phase 06F**: ✅ xong — 9 mục stabilization (xem mục "Kiểm chứng Phase 06F" bên dưới);
  **dừng chờ** training data do người review + nghiệm thu trước khi fine-tuning thật.
- **Đánh giá engineering thật**: pending by design — cần dataset geometry hoàn tất +
  authorization; các self-test hiện tại dùng fixture tổng hợp + model TEST-ONLY.
- Phase 07 (model registry), 08 (dictionary strategy): chưa triển khai.
- Transform-preview subprocess (ý tưởng trong bản nháp spec 05): **loại khỏi phạm vi 05C**
  (không nằm trong yêu cầu user; ghi trong DECISIONS.md).

## Kiểm chứng Phase 06A–06C (2026-12-30)

- Parity evaluator: `scripts/phase06_evaluator_parity.py` (global python) → **10/10 fixture OK**
  (exact match, biên IoU=0.5 strict, ignore/don't-care, polygon invalid, empty GT/pred,
  greedy one-to-one, duplicate, multi-image aggregate). Phát hiện + sửa khác biệt
  zero-denominator của `combine_results` (D6-2).
- Worker self-test (`.opencode/tmp/phase06_selftest/`, fixture tổng hợp 4 ảnh 640×480 +
  model smoke TEST-ONLY từ 05D, GPU thật): exit 0, `complete=true`, parity OK,
  5 eligible GT + 1 ignored GT, artifacts đủ: predictions.jsonl (toạ độ gốc, score=null),
  official_metrics.json (P=0.5 R=0.2 H=0.286 — synthetic, không phải tín hiệu chất lượng),
  per_image/matches/error_registry/performance (GPU peak 712 MiB, 3.17 ips)/stratified
  (text-size/resolution/orientation/category), overlays 01–06, sheets FP/FN/uncertain.
- Resolution benchmark: 960 (scale 2.0, input 960×1280) + native (480×640, scale 1.0) OK,
  results.json/csv ghi đủ latency/FP/FN/small-text recall/peak GPU.
- Backend suite: `pytest tests -q` → **113 passed, 2 deselected (slow)**.

## Kiểm chứng Phase 06D (2026-12-30)

- **Backend**: `backend/evaluation/orchestrator.py` (full lifecycle: create/preflight/
  prepare-export/GPU lock/launch/poll progress/cancel+grace/recovery/metrics/errors/
  review/hard-case export/artifacts/traversal guard/compare), `prepare.py` (export cache
  theo sha256), `contracts.model_dir_name` (fix bug path Windows — D6-9), routes
  `/api/evaluation/*` (18 endpoint), `main.py` phase-06/APP_VERSION 0.6.0, schema v5
  (evaluation_runs/evaluation_events + backup), OCR GPU gate trong `services/ocr_jobs.py`
  (D6-11).
- **Tests mới**: `tests/fake_eval_worker.py` (fake worker đúng contract: progress.json
  stages, CANCEL→130, artifacts, FAKE_EVAL_MODE ok/fail/slow) +
  `tests/test_evaluation_06d.py` → **11 passed**: validation (models/test-auth/unknown
  model), test-partition có authorization → completed, lifecycle completed (metrics
  summary, artifacts, review history 2 lần, export json/csv, images+overlays, logs,
  compare), worker fail → failed + log tail, cancel → cancelled + file CANCEL,
  GPU lock chặn eval, OCR gate (wait/release/cancelled), recovery sau restart →
  failed "interrupted", traversal guard, API smoke + 400/404.
- Suite đầy đủ: `pytest tests -q` → **124 passed, 2 deselected (slow)**.
- **Frontend**: `types.ts` (Phase 06 types + FP_REVIEW_TAXONOMY + RESOLUTION_CANDIDATES),
  `services/api.ts` (18 endpoint), `stores/evaluationStore.ts` (polling detail/log,
  results, compare), `pages/EvaluationPage.tsx` (create form: dataset version/model/
  baseline/partition+authorization/mode A-B/resolution/thresholds/resolution benchmark;
  runs table; detail+events+log; official metrics table; error registry + review;
  hard-case export; images+overlays; compare), route `/evaluation`, link từ TrainingPage.
  `npm run build` (tsc -b) OK; `vitest` → **14 passed**.
- Ghi chú: E2E thật (GPU + model pretrained + fixture GT) để dành cho 06E theo spec §30–§33.

## Kiểm chứng §28.1 — Transform inspection CLI (2026-12-30)

- `scripts/phase05_transform_inspect.py` (chạy bằng global py312, KHÔNG cần frontend mới):
  nạp chain transform chính thức từ `PP-OCRv5_server_det.yml` qua
  `ppocr.data.imaug.create_operators` và chạy từng bước trên sample thật.
  Inputs: `--image`+`--labels`, `--label-line-file`, hoặc `--dataset-version`+`--split`
  (layout `det/{split}.txt`, đường dẫn ảnh tương đối version root — đã fix base path);
  `--seed` deterministic; output: `original.png`, `transformed.png` (denormalize),
  `threshold_map/shrink_map` (.png+.npy), `reports.json` (báo cáo từng op,
  `polys_transformed`, `polys_stats`: n_gt/n_ignored/n_care/n_clipped_or_oob/
  effective_min_side_px qua `cv2.minAreaRect`/bins <8, 8–16, 16–32, ≥32 px/
  `small_text_represented`, `repo_commit`).
- **Phát hiện quan trọng (hành vi chính thức, không phải bug)**: `EastRandomCropData`
  (`PaddleOCR/ppocr/data/imaug/random_crop_data.py:466`) crop một cửa sổ ~640×640 quanh
  vùng có GT và **chỉ giữ polygon không nằm trọn ngoài cửa sổ** (`is_poly_outside_rect`) —
  nên số GT tham gia supervision phụ thuộc cửa sổ crop + seed (fixture 5 GT: seed 7 →
  n_gt=1, seed 42/123 → n_gt=2). Text nhỏ ngoài cửa sổ crop không đóng góp supervision
  trong step đó — CLI expose điều này per-sample để đánh giá "small text adequately
  represented". IaaAugment Resize 0.5–3× + CopyPaste cũng thay đổi số lượng GT.
- Self-test: fixture `.opencode/tmp/transform_diag/` (sample 800×600, 4 box care
  12/16/35/70 px + 1 ignored) — chạy OK exit 0 cả 3 seed + chế độ `--dataset-version`
  (fixture `version_fixture/`). Các op chính thức: DecodeImage → DetLabelEncode →
  CopyPaste (cần `ext_data` hợp lệ — CLI tự dựng từ load-ops của chính sample) →
  IaaAugment → EastRandomCropData → MakeBorderMap → MakeShrinkMap → NormalizeImage →
  ToCHWImage → KeepKeys (trả **list** — dấu hiệu kết thúc chain).

## Kiểm chứng §28.2/§28.3 (2026-12-30)

- **§28.2 Stop/resume lifecycle** — `tests/test_training_lifecycle_slow.py`
  (marked slow, deselect mặc định; **GPU thật**, workspace cô lập temp, synthetic
  smoke dataset, KHÔNG phải real fine-tuning): `1 passed in 27.6s`.
  Lifecycle đã verify: create smoke run (epoch_num=3, save_epoch_step=1) → running →
  checkpoint `best_accuracy.pdparams` ổn định trên đĩa → `stop_run` giữa chừng →
  **cancelled** + `cancel_requested=True` + checkpoint nguyên vẹn + được ghi vào
  `run.checkpoints` → `resume_run` → run mới (`resumed_from` trỏ run cũ, TEST-ONLY)
  có `config_run.yml` đặt `Global.pretrained_model` **đúng bằng** checkpoint cũ
  (reload thật — assert đường dẫn) → **completed**, có checkpoint mới, log có dòng
  pretrained. **Phân biệt semantics (spec §28)**: official `tools/train.py` chỉ hỗ trợ
  **weights-only initialization** (`Global.pretrained_model`); optimizer/scheduler state
  KHÔNG được restore (official không hỗ trợ), epoch bắt đầu lại từ 1 — đây là
  khởi tạo lại weights, KHÔNG phải full training resume. Đã ghi trong test + docstring.
- **§28.3 Slow regression tests** — `tests/test_ocr_real.py -m slow`: **2 passed in 26.9s**
  (`test_real_det_only_pile_layout`, `test_real_det_paddle_drawing_002`): worker thật
  (global py312 + paddlepaddle-gpu), `pipeline_root` symbol_matching thật, model
  PP-OCRv5_server_det/rec cached, không mock, qua API thật (TestClient). Không còn
  blocker môi trường; 2 test này không còn "deselected vì thiếu env".
- Suite mặc định sau khi thêm test mới: xem ghi chú bên dưới (test slow bị deselect
  mặc định theo `pytest.ini -m "not slow"`).

## Việc §28 — hoàn tất

Cả 3 mục verification §28.1/§28.2/§28.3 đã xong (ghi ở 2 mục trên). Không task nào
trigger real fine-tuning ngoài ý muốn trong suốt quá trình (chỉ synthetic smoke).

## Kiểm chứng Phase 06E (2026-12-30)

- Setup: workspace cô lập `workspace_e2e/` (port 8082); dataset **E2E06 v1** từ 10 ảnh
  synthetic 640×480 có GT known (mỗi ảnh 2–3 thanh + 1 thanh nhỏ 10–14 px), splits 7/1/2,
  export `["det","rec"]`; project E2E06-DIAG: auto-annotate `det_only` trên drawing_002 +
  pile_layout → overlay + proposals (505/122) vào `docs/evidence/phase_06/diagnostics/`
  — **chỉ diagnostic thị giác, không report accuracy** (§30).
- 4 run qua UI (GPU RTX A1000 thật, worker subprocess):
  1. `eval_20261230_123719` **failed** — prepare-export bug `-o` (D6-13); giữ lại làm bằng
     chứng failure handling;
  2. `eval_20261230_123852` **completed** (val, smoke + pretrained, benchmark 960/1920/native):
     official P/R/hmean = 0, tp 0 / fp 0 / fn 4 (SYNTHETIC); parity OK; overlays 01–06 +
     contact sheets + exports hard-case json/csv; GPU peak 2596.5 MiB;
  3. `eval_20261230_124745` **cancelled** — partition test yêu cầu authorization (Run B:
     thiếu auth → API 400 + nút create disabled); có auth → authorize → cancel giữa lúc
     worker đang eval → events `cancel requested` → `cancelled (exit 130)`, worker log
     `[cancelled] … (CANCEL flag)`;
  4. `eval_20261230_124810` **completed** (val, smoke-only, không benchmark) → dùng cho
     "So sánh run" A↔D (`compatible: có · khác config hash`).
- Integrity (§31-17/18): base ckpt sha256 `2802f7d4…` = expected; smoke ckpt
  `f99d8695…` recorded (export_report) = disk; dataset checksums **72/72 OK**; ảnh gốc
  dataset so với source setup: 0 mismatch → weights + ảnh gốc không bị sửa.
- Bug tìm thấy + sửa trong 06E: prepare.py truyền 2 cờ `-o` riêng lẻ (argparse chỉ giữ cờ
  cuối → `save_path=None`, D6-13, có regression test); CSV export hard-case lặp key dict
  envelope thay vì `cases` (D6-14). Ghi nhận không sửa: `GET /api/datasets/dictionary` bị
  route `{dataset_id}` che (404, có sẵn từ trước); exporter yêu cầu `rec/{split}.txt` kể cả
  khi det-only (D6-15).
- Suite sau 06E: backend **125 passed, 3 deselected** (40.1 s); frontend build OK +
  **vitest 14 passed**.
- Báo cáo cuối §33: `docs/PHASE_06_FINAL_REPORT.md`. Evidence: `docs/evidence/phase_06/`
  (55 files: run_A artifacts, run_C cancel, diagnostics, integrity_result, snapshots).
- **Dừng sau Phase 06** — chờ nghiệm thu user + GT kỹ thuật thật do người review (§33).

## Kiểm chứng Phase 06F — Pre-training Stabilization (2026-12-30)

Phạm vi 06F: 9 mục stabilization trước khi fine-tuning thật. Ràng buộc: không kiến trúc
mới/không dependency mới/không feature lớn; KHÔNG bắt đầu Phase 07; KHÔNG fine-tuning
engineering thật; dừng sau stabilization chờ training data do người review.

1. **Det-only export + integrity (D6-16)** — `backend/datasets/exporter.py`:
   `_verify_integrity(..., types)` chỉ kiểm tra rec khi `"rec" in types`; det-only →
   `dictionary=[]` (không phụ thuộc rec dictionary), báo cáo unsupported_characters gated.
   Test: `test_export_det_only_needs_no_rec_artifacts` (tests/test_datasets.py).
   Workaround ở D6-15 (phải export kèm rec) không còn cần thiết.
2. **Dictionary route (D6-17)** — `backend/api/routes_datasets.py`: route tĩnh
   `/api/datasets/dictionary` + `/dictionary/compatibility` khai báo TRƯỚC
   `/api/datasets/{dataset_id}` (FastAPI khớp theo thứ tự). Test:
   `test_dictionary_route_not_shadowed_by_dataset_id`.
3. **Full resume vs weights-only (D6-18)** — `backend/training/orchestrator.py`:
   `resume_override_for()` chọn cơ chế chính thức theo sibling `.pdopt`/`.states`:
   full → `Global.checkpoints` (prefix không đuôi); không có → `Global.pretrained_model`
   (chỉ weights), UI dán nhãn "Continue from weights". `config_gen.ALLOWED_OVERRIDES` +
   validator `_checkpoint_prefix` (prefix trần, bắt buộc có `.pdparams`).
   `load_model` cho nhánh checkpoints ưu tiên (`elif pretrained_model`) nên URL backbone
   trong base config bị bỏ qua khi full resume — semantics chính thức, không phải xung đột.
   - **GPU thật**: `tests/test_training_lifecycle_slow.py::test_stop_midrun_and_resume_official_checkpoint`
     **passed** (23.7 s): run đầu cancelled + checkpoint record intact; run resume
     **completed** qua nhánh `Global.checkpoints` (log có "resume from", không có
     "train from scratch"); config assert `Global.checkpoints == <prefix>`.
   - Unit: `test_resume_override_for_selects_official_mechanism` (cả 2 nhánh),
     `test_generate_run_config_checkpoint_prefix_validation` (tests/test_training.py).
4. **Parity mở rộng** — `scripts/phase06_evaluator_parity.py`: 10 → **15 fixture**
   (+ `tp_fp_fn_mixed`, `split_gt_two_preds_no_match`, `merge_two_gt_one_pred`,
   `exact_duplicate_pred`, `degenerate_zero_area_polygons`) → **15/15 OK**
   (global py312, paddle 3.2.2). Test `test_parity_fixture_matrix_adapter_counts`
   (tests/test_evaluation_06a.py) ghim số đếm adapter cho ma trận fixture.
5. **Error explorer toàn bộ TP/FP/FN (D6-20)** — worker ghi registry một record cho mỗi
   gt/pred với `status` ∈ {tp, fp, fn, ignore, invalid} (từ repro indices) + merge
   categories/evidence diagnostics; UI (EvaluationPage) thêm status chip màu + bộ lọc
   status kèm số đếm. E2E Run E: registry = **4 record `fn`** (ảnh val 4 GT, model smoke
   không dự đoán gì); API `/api/evaluation/runs/{id}/errors` trả đủ 4 kèm status.
   Thay ghi chú "FN không vào registry" của D6-15 cho mục đích explorer.
6. **Hard-case dedup (D6-19)** — nguyên nhân "5 case cho 4 GT" (Run A): 4× priority-1
   `missed_by_all_models` + 1× priority-3 `small_text_failure` cùng `gt_index=2` (h=14).
   Sửa `build_hard_cases`: một slot cho mỗi `(image, gt_index)` qua p1/p2/p3 (seen_gt);
   small-text trở thành **evidence** của case p1 (`small_text`, `small_text_threshold_px=16`)
   thay vì case trùng; p4–p6 dedup theo `(category, image, model_ids)`.
   Run E: **total=4** (cùng dữ liệu trước đây cho 5). Test: tests/test_evaluation_06f.py
   (3 test: one-slot-per-GT, small-text không re-queue, repeated-diag dedup).
7. **Benchmark fields (D6-21)** — mỗi dòng `resolution_benchmark` ghi rõ
   `requested_resolution`, `resize_policy`, `max_side_limit`, `tensor_dims_seen` (kích
   thước tensor THỰC fed vào predictor), `effective_resize_scale_mean` + mirror CSV.
   Run E xác minh: 960 → dims [[960, 1280]] scale 2.0 · 1920 → [[1920, 2560]] scale 4.0 ·
   native → [[480, 640]] scale 1.0 (policy `min`). hmean=0 đúng kỳ vọng model TEST-ONLY.
8. **Tests** — focused test cho từng mục (mục 1–7 ở trên); suite đầy đủ backend
   **133 passed, 3 deselected** (40.7 s); slow lifecycle **passed**; frontend
   `npm run build` OK + **vitest 14 passed**. Mọi test Phase 01–06 giữ nguyên, không regress.
9. **Docs** — mục này + DECISIONS.md **D6-16…D6-21**; D6-15 ghi chú superseded.

E2E Run E: `eval_20261230_135437` **completed** (val, smoke-only, benchmark
960/1920/native, ~20 s) — artifact tại
`workspace_e2e/evaluation_runs/eval_20261230_135437/` (error_registry 4 fn,
hard_cases total=4, resolution_benchmark fields đầy đủ).

**Dừng sau 06F stabilization** — không bắt đầu Phase 07, không fine-tuning thật;
chờ training data do người review + nghiệm thu.

## Bugfix: `ann_code` trùng giữa 2 project (2026-12-30, sau 06F)

User chạy thật với 2 project (demo + "drawing") → phát hiện rectified crop preview
broken cho toàn bộ annotation của project "drawing" (297/926 crop 404). Root cause +
fix + regression chi tiết trong DECISIONS.md **D6-22**: `ann_code` chỉ unique trong
project; crop giờ resolve scope theo image, CRUD/review/recognize dùng internal id
(`AnnotationOut.id` mới, additive), code mơ hồ không scope → 409 thay vì ghi nhầm
project. Verify trên workspace thật: **926/926 crop = 200**; backend suite
**140 passed, 3 deselected**; frontend build OK + vitest 14 passed. Lưu ý vận hành:
cần restart server (backend code change) và refresh trình duyệt (frontend build mới).

## Bugfix: rectified crop trắng ở polygon xoay 45° / vertex trùng (2026-12-30)

User báo preview crop trắng trơn dù vùng có chữ (ann-001166, polygon xoay −45.5°).
Hai bug trong `backend/services/crop.py`: (1) `_order_points` sum/diff thoái hóa tại
±45° → 2 đỉnh collapse → warp suy biến → crop trắng; (2) 53 annotation có vertex trùng
nhau (data từ pipeline OCR, project "drawing") → hậu quả tương tự. Fix: sort góc quanh
centroid + roll theo min(x+y); dedup vertex; concave/3 điểm → minAreaRect; <3 điểm →
422. Verify workspace thật: **56/56 crop broken trước đó giờ có content**; suite
**149 passed, 3 deselected** (9 test mới `tests/test_crop_service.py`). Chi tiết:
DECISIONS.md **D6-23**. Lưu ý: nguồn data tạo vertex trùng chưa sửa (cần geometry
gate riêng); user cần restart server + refresh trình duyệt.

## Phase 06G-lite: Auto-OCR chọn detection model per-job (2026-12-31)

Panel Auto-annotate có dropdown **Detection model**: official (config
default) + các export det từ model registry (`ft:<run_id>`, hiện chip
TEST-ONLY khi run smoke); pretrained checkpoint-only bị lọc. Payload job
nhận `det_model` (registry id) → `resolve_det_model()` → worker chạy
`det_model_dir` tuyệt đối (cache key predictor chứa dir); provenance
annotation ghi `det_model_ref`/`det_test_only`; ref hỏng → 400 trước khi
tạo job. Verify GPU: model smoke finetune chạy gpu:0, box khớp fixture 05D
100% (conf 0.837) vs 4 box của official trên cùng ảnh; ref unknown → 400
không để job rác; UI kiểm bằng trình duyệt. Suite **159 passed** (10 test
mới), FE build + vitest OK. Chi tiết + ràng buộc paddlex: DECISIONS.md
**D6-24**. Chỉ DET — REC finetune (char-dict) để ngỏ.
## Từ điển nhận dạng mở rộng (VN có dấu) — Phase 06G+ (2026-12-31)

Dataset Builder có khối **Character dictionary**: hiện compatibility với
dict official (18383 ký tự), nút **Materialize extended dictionary** tạo
file append-only `workspace/dictionaries/vn_extended_<hash12>.txt`
(pretrained trước + ký tự thiếu sorted), toggle **Use pretrained** để
revert. Validate/preview/export/summary nhận
`dictionary: {mode:"imported", path}`; path chỉ chấp nhận trong thư mục
dictionaries (400 nếu ngoài). Ký tự control (U+000A…U+2029) không đưa
được vào dict line-based → loại khỏi extension + báo riêng
`unrepresentable_characters`. Verify dữ liệu thật (project `drawing`):
thêm 15 ký tự (space + 14 chữ VN: À Â Đ Ấ Ầ Ằ Ặ Ế Ỉ Ị Ọ Ộ Ớ Ự) → 18398,
0 dòng rỗng; unsupported warnings 53→2 (2 còn lại = U+000A trong 3
annotation, cần dọn transcription). Suite **165 passed** (6 test mới
`tests/test_extended_dictionary.py`), FE build + vitest OK. Chi tiết:
DECISIONS.md **D6-25**. **Còn treo**: toàn bộ 1278 annotation reviewed
có `text_presence="unknown"` → `eligible_rec=0` dù dict nào; cần quyết
định batch-confirm presence / manual / đổi semantics trước khi REC
export-finetune có dữ liệu.

## Batch-confirm text presence — Phase 06G+ (2026-12-31)

`POST /api/projects/{pid}/confirm-presence` điền presence=text cho các
annotation đã review geometry+transcription (không rỗng), presence còn
`unknown` — không ghi đè lựa chọn hiện (text/non_text/ambiguous),
idempotent. `dataset-summary` có `presence_unconfirmed_count`; nút
**Confirm text presence (N)** trên summary card của Dataset Builder.
Mở khóa REC eligibility (gate đòi presence=text, trước cả dict gate).
Live read-only: project `drawing` có đúng 1278 annotation chờ confirm
(hiện eligible_rec=0); demo 539 eligible sẵn. Suite **167 passed**
(test mới `tests/test_bulk_presence.py`), FE build + vitest OK. Chi
tiết: DECISIONS.md **D6-26**. User restart server + Ctrl+F5 rồi bấm nút
để mở khóa dữ liệu REC cho fine-tune.

## Auto-repair polygon hỏng — Phase 06G+ (2026-12-31)

`POST /api/projects/{pid}/repair-polygons` sửa tự động đúng 2 loại polygon
chặn export: `polygon_self_intersection` (hull_refit — giữ nguyên tập đỉnh
gốc) và `polygon_out_of_bounds` (clamp vào biên ảnh, có thể kèm
hull/bbox_refit). Không bịa đỉnh ngoài extent gốc; không đổi
status/review/presence; ghi audit `provenance.polygon_repair`; báo cáo
before/after từng annotation; idempotent. Reason geometry khác (zero area
thiếu đỉnh…) chỉ báo cáo, không tự sửa. `dataset-summary` có
`bad_polygon_count`; nút **Repair bad polygons (N)** + bảng before/after
trên Dataset Builder. Suite **172 passed** (test mới
`tests/test_polygon_repair.py`, 5 test), FE build + vitest OK. Live
read-only workspace thật: drawing 69 + demo 2 = đúng 71 polygon hỏng đã
chẩn đoán. Chi tiết: DECISIONS.md **D6-27**. User restart server +
Ctrl+F5 → bấm Repair cho cả 2 project → xem báo cáo → Materialize
dictionary → re-export. Sau repair, 3/5 ảnh block đã `geometry_complete=1`
→ DET eligible 1→4 ảnh; `f3aa617f` (418 proposed) cần review tay.
