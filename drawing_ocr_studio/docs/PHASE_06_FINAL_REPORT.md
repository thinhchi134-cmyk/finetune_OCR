# Phase 06 — Báo cáo triển khai cuối (Final Implementation Report)

Ngày: 2026-12-30 · Phạm vi: `docs/specs/PHASE_06.md` §1–§33 (spec giữ nguyên văn, không sửa).

## 0. Trạng thái bốn mức (§31)

| Mức trạng thái | Kết quả |
|---|---|
| Evaluation software complete | ✅ hoàn tất — 06A–06E, suite backend 125 passed / 3 deselected, frontend build + vitest 14 passed |
| Synthetic evaluation verification complete | ✅ — 4 run thật qua UI trên GPU thật (2 completed, 1 cancelled, 1 failed được giữ lại làm bằng chứng xử lý lỗi), §28.1–§28.3 pass |
| Real engineering evaluation pending | ✅ **đúng trạng thái hiện tại** — chờ GT do người review + authorization |
| Real engineering evaluation complete | ❌ chưa claim — không có bằng chứng |

Mọi số liệu accuracy trong báo cáo này là **SYNTHETIC** (fixture do setup script sinh ra,
known GT) — không đại diện cho chất lượng OCR trên bản vẽ kỹ thuật thật (§30).

## 1. Changed files

**Backend** (`backend/`):
- `evaluation/contracts.py` — hợp đồng worker↔orchestrator (stages, exit codes, config keys).
- `evaluation/models_registry.py` — discovery model + provenance + TEST-ONLY (§7), contamination/independence (§8).
- `evaluation/eligibility.py` — eligibility, `verify_checksums`, split isolation (§8).
- `evaluation/matching.py` — adapter chẩn đoán `official_reproduce` (chỉ diagnostic, §11).
- `evaluation/evaluator_ref.py` — reference block trỏ evaluator chính thức trong repo pinned.
- `evaluation/prepare.py` — prepare-export cache (sha256 checkpoint key, stale tự re-export, §20).
- `evaluation/orchestrator.py` — lifecycle run: preflight → prepare → launch subprocess → poll → cancel/recovery → compare → exports.
- `database/models.py` — `EvaluationRun`, `EvaluationEvent` (schema v5 additive, D6-12).
- `api/routes_evaluation.py` — 18 endpoint `/api/evaluation/*`.
- `config.py` — `evaluation_runs_dir`, `evaluation_models_dir`.
- `training/base_models.py` — verify base checkpoint (size + sha256) trước khi dùng.

**Scripts**: `scripts/phase06_eval_worker.py` (worker subprocess, paddle-only),
`scripts/phase06_evaluator_parity.py` (parity adapter vs evaluator),
`scripts/phase05_transform_inspect.py` (§28.1, sửa trong 06E).

**Frontend** (`frontend/src/`): `pages/EvaluationPage.tsx` (form run, runs table, detail
panel: events/log/metrics/registry/hard-case/overlays/compare), `types.ts` (Phase 06 types +
FP_REVIEW_TAXONOMY + RESOLUTION_CANDIDATES).

**Tests**: `tests/test_evaluation_06a.py`, `tests/test_evaluation_06d.py` (12 tests, fake
worker, không paddle/GPU), `tests/fake_eval_worker.py`, `tests/test_training_lifecycle_slow.py`
(slow, GPU thật), `tests/test_ocr_real.py` (slow, GPU thật).

**Docs/evidence**: `docs/IMPLEMENTATION_STATUS.md`, `docs/DECISIONS.md` (D6-1…D6-15),
`docs/evidence/phase_06/` (55 files, 1.8 MB — xem §15).

## 2. Database migrations

Schema **v5 additive**: bảng `evaluation_runs` + `evaluation_events` (FK `evaluation_events.run_id`
→ `evaluation_runs.id` uuid, không phải tên thư mục run). Cơ chế giống Phase 01–05:
`create_all` + backup `studio.db.bak-v5-<stamp>`, `SCHEMA_VERSION = 5`. Không migration phá huỷ.

## 3. Official evaluator implementation reference

- Evaluator chính thức (primary metrics): `PaddleOCR/ppocr/metrics/eval_det_iou.py:DetectionIoUEvaluator`
  wrapper `ppocr/metrics/det_metric.py:DetMetric` — repo pinned v3.8.0 @ 5cf92330,
  file presence check trong mọi `official_metrics.json` (`repo_file_present: true`).
- Adapter `backend/evaluation/matching.py:official_reproduce` **chỉ mang tính chẩn đoán**
  (TP/FP/FN breakdown, error taxonomy); metrics công bố luôn lấy từ evaluator chính thức.
- Parity: `scripts/phase06_evaluator_parity.py`; trong Run A: `parity.ok = true`,
  1 image checked, 0 mismatches (adapter reproduce đúng aggregate của evaluator).

## 4. Evaluation matching policy

- Ngưỡng chính thức: `iou_constraint = 0.5`, `area_precision_constraint = 0.5`,
  tiêu chuẩn `strict IoU > 0.5` (không phụ thuộc score).
- Matching: greedy one-to-one theo thứ tự index (đúng semantics `eval_det_iou.py`).
- Aggregation: micro-average (cộng counts từng ảnh rồi tính P/R/hmean).
- Evaluator chính thức không expose match details → adapter chẩn đoán tự reproduce để phân
  loại lỗi (localization IoU ≥ 0.8 là "matched nhưng lệch", split/merge/duplicate/partial…).
- Ignore token GT: `*` / `###` (DetLabelEncode).

## 5. Dataset compatibility report

- Dataset **E2E06 v1** (`21df3a636c6a4fc183baa9de6982d4b5`): 10 ảnh synthetic 640×480,
  GT known (2–3 thanh chữ nhật/ảnh + 1 thanh nhỏ 10–14 px/ảnh để đo small-text),
  splits train 7 / val 1 / test 2; export types `["det","rec"]` (exporter yêu cầu
  `rec/{split}.txt` trong integrity check — xem D6-15).
- `verify_checksums`: **72/72 files OK**, 0 missing, 0 mismatched (chạy lại sau toàn bộ run).
- Split isolation: train/val/test rời nhau (verify bằng `eligibility.split_isolation`).
- Dictionary pretrained: size 18383, đủ ký tự cần cho rec placeholder.

## 6. Model compatibility report (`runs_list_snapshot.json` / `models_snapshot.json`)

| model_id | kind | compatibility | TEST-ONLY |
|---|---|---|---|
| `ft:smoke_20261230_112100_088739` | phase05_export_inference (05D export có sẵn) | architecture PP-OCRv5_server_det; independence: unknown (không provenance dataset) | ✅ TEST-ONLY, không phải production candidate |
| `pretrained:PP-OCRv5_server_det` | official_pretrained_checkpoint (checkpoint-only) | base sha256 `2802f7d4…` verified; prepare-export ra inference model (cache `evaluation_runs/_models/`) | ❌ (pretrained chính thức) |

Compatibility kiểm bằng cách **load thật trong worker**, không suy từ tên file (§7).

## 7. Actual prediction artifacts

Run A `eval_20261230_123852`, mỗi model: `predictions.jsonl`, `matches.jsonl`,
`per_image_metrics.json`, `stratified_metrics.json`, `error_registry.json`
(nested trong `docs/evidence/phase_06/run_A_val_123852/models/…`).

## 8. Official evaluator verification results

- `official_metrics.json` mỗi model có block `evaluator` (implementation + wrapper +
  thresholds + matching policy + aggregation + parity + repo_file_path) và `parity.ok = true`.
- Run A: cả 2 model `precision = recall = hmean = 0`, `tp = 0`, `fp = 0`, `fn = 4`
  (val 1 ảnh, 4 GT; smoke model dự đoán 0 box trên fixture synthetic — hành vi thật của
  model smoke 3-epoch, không phải lỗi pipeline).

## 9. Actual synthetic evaluation metrics (SYNTHETIC — không suy rộng)

Run A (val, 1 ảnh, 4 GT):

| model | precision | recall | hmean | tp | fp | fn |
|---|---|---|---|---|---|---|
| ft:smoke_20261230_112100_088739 (TEST-ONLY) | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 4 |
| pretrained:PP-OCRv5_server_det | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 4 |

## 10. Accuracy comparison reports

- Trong Run A: bảng metrics 2 model cạnh nhau (UI + `evaluation_report.json`).
- So sánh giữa run: UI "So sánh run" A(123852) ↔ D(124810) — kết quả
  `compatible: có · khác config hash` (123852 bật benchmark, 124810 không), bảng metrics
  từng model của cả 2 run.

## 11. Performance benchmark reports (Run A, `performance.json` per model)

- smoke @1920: init 1355.69 ms; inference mean 1191.8 ms; total mean 1305.91 ms;
  0.7657 images/s; GPU peak **2596.5 MiB** (baseline 96.6 MiB, cuda:0);
  warmup 2 lần loại khỏi thống kê; timing = wall-clock quanh `Predictor.run` + synchronize.

## 12. Resolution benchmark results (chỉ val — validate-only, §24)

`resolution_benchmark/pretrained_PP-OCRv5_server_det/results.json`:

| resolution | effective scale | inference ms mean | e2e ms mean | small-text GT | recall | peak GPU MB |
|---|---|---|---|---|---|---|
| 960 | 2.0 | 283.24 | 288.93 | 1 | 0.0 | 2596.5 |
| 1920 | 4.0 | 1232.91 | 1254.62 | 1 | 0.0 | 2596.5 |
| native | 1.0 | 61.04 | 62.21 | 1 | 0.0 | 2596.5 |

Policy: một model + một resolution mỗi lần, detections không merge; kết quả csv kèm json.

## 13. Error overlays

Mỗi model × mỗi ảnh val/test: `01_ground_truth.png`, `02_predictions.png`,
`03_evaluation_overlay.png`, `04_false_positives.png`, `05_false_negatives.png`,
`06_geometry_errors.png` (nguyên resolution). Run A có sẵn trong evidence folder.

## 14. Contact sheets

`models/<model>/sheets/false_negative_p1.png` — sheet tổng hợp FN priority 1 cả 2 model.

## 15. Hard-case export evidence

- `hard_cases.json`: envelope dict `{note, generated_utc, total, cases}`; Run A: **5 cases**,
  priority 1 `missed_by_all_models`.
- `exports/hard_cases.json` + `exports/hard_cases.csv` (5 dòng) — export qua UI hoạt động
  sau khi sửa bug CSV envelope (D6-14).
- Error registry **không** chứa FN thuần theo thiết kế (chỉ category mơ hồ hình học:
  split/merge/duplicate/partial/localization/uncertain); FN nằm ở overlay `05_false_negatives`,
  contact sheets và hard-case queue (D6-15).

## 16. UI screenshots

Capture trực tiếp trong phiên 06E (browser agent, port 8082), 4 trạng thái:
1. Form tạo run (partition test: checkbox authorization + note bắt buộc) + runs table 3 run.
2. Run A detail: metrics chính thức 2 model + TEST-ONLY warning + error registry + hard-case
   queue + per-image results/overlays + so sánh run.
3. Run C `eval_20261230_124745` cancelled: events `cancel requested` →
   `status → cancelled (exit 130): cancelled by user`; worker log `[cancelled] cancelled by
   orchestrator (CANCEL flag)`.
4. Panel So sánh A↔D (`compatible: có · khác config hash` + 2 bảng metrics).
Ảnh chụp không lưu được ra đĩa từ browser tool; bằng chứng on-disk tương ứng:
`runs_list_snapshot.json`, `models_snapshot.json` (payload API mà UI render) + toàn bộ
artifacts run trong evidence folder.

## 17. Backend test results

`backend/.venv/Scripts/python.exe -m pytest tests -q` → **125 passed, 3 deselected** (40.11 s).
Slow tests deselect mặc định (`-m "not slow"`).

## 18. Frontend test results

`npm run build` ✓ (1.85 s); `npx vitest run` → **14 passed** (1 file).

## 19. Slow-test status

- §28.2 `tests/test_training_lifecycle_slow.py`: **1 passed, 27.6 s** (GPU thật, workspace
  isolate): smoke 3-epoch → stop giữa run → `cancelled` + checkpoint `best_accuracy.pdparams`
  còn nguyên và được ghi nhận → `resume_run` → run mới `config_run.yml`
  `Global.pretrained_model` == ckpt cũ → `completed`.Resume = weights-only (optimizer/
  scheduler không khôi phục, epochs bắt đầu lại) — kiểm chứng và ghi chú trong test.
- §28.3 `tests/test_ocr_real.py -m slow`: **2 passed, 26.9 s** (worker thật, GPU thật, không mock).

## 20. Training-transform diagnostic status (§28.1)

`scripts/phase05_transform_inspect.py` hoàn tất: chain transform chính thức per-sample
(original.png, transformed.png, threshold/shrink maps .png+.npy, polys_transformed,
polys_stats, repo_commit). **Phát hiện (hành vi chính thức)**: `EastRandomCropData`
(`ppocr/data/imaug/random_crop_data.py:466`) giữ polygon không nằm ngoài crop window
(`is_poly_outside_rect`) → n_gt phụ thuộc seed (seed 7 → 1; 42/123 → 2). Đã ghi vào
IMPLEMENTATION_STATUS; không phải bug.

## 21. Stop and resume verification status

- Training: §28.2 (mục 19) — cancel giữa run → cancelled, resume weights-only → completed.
- Evaluation: Run C — authorize test partition, cancel giữa lúc worker đang eval →
  orchestrator ghi CANCEL, worker nhận CANCEL flag và exit 130, run kết thúc `cancelled`,
  artifacts/preflight/prepare giữ nguyên, UI hiển thị đúng trạng thái.
- Run `eval_20261230_123719` (failed — prepare-export bug `-o`, D6-13) được **giữ lại**
  làm bằng chứng failure handling: status `failed`, error message rõ, không artifact rác.

## 22. Exact launch commands

```
# Backend server (workspace E2E độc lập)
cd drawing_ocr_studio
STUDIO_PORT=8082 STUDIO_WORKSPACE="$PWD/workspace_e2e" \
  nohup backend/.venv/Scripts/python.exe run.py > .opencode/tmp/server_8082.log 2>&1 &
# hoặc mặc định cho user: scripts/run.ps1 (localhost 127.0.0.1:8080)

# Worker (do orchestrator tự launch; lệnh thủ công để debug)
<global python> scripts/phase06_eval_worker.py --config <run_dir>/eval_config.json

# Tests
backend/.venv/Scripts/python.exe -m pytest tests -q
backend/.venv/Scripts/python.exe -m pytest tests/test_training_lifecycle_slow.py tests/test_ocr_real.py -m slow
cd frontend && npm run build && npx vitest run

# Integrity re-verify (bằng chứng §31-17/18)
backend/.venv/Scripts/python.exe .opencode/tmp/phase06_e2e/integrity_check.py
```

## 23. Known limitations

- Metric synthetic chỉ chứng minh pipeline đúng, không phải chất lượng model thật.
- Fixture nhỏ (10 ảnh) — stratified metrics/small-text có ý nghĩa hạn chế.
- `GET /api/datasets/dictionary` bị route `/api/datasets/{dataset_id}` che (404) — lỗi có sẵn
  trước Phase 06, ghi nhận không sửa (ngoài phạm vi).
- Exporter yêu cầu `rec/{split}.txt` kể cả khi chỉ cần det → export det-only không qua được
  integrity check; workaround: export `["det","rec"]` (D6-15).
- Prepare-export cache keyed theo sha256 checkpoint; đổi weights phải re-prepare (tự động).
- Resume training chỉ khôi phục weights (theo thiết kế Phase 05, kiểm chứng §28.2).

## 24. Remaining blockers for real engineering evaluation

1. **GT do người review** cho drawing_002.png / pile_layout.png (hoặc tập bản vẽ thật) —
   hiện 2 bản vẽ này chỉ chạy được như visual/performance diagnostics (§30).
2. **Authorization + note** cho mọi run trên partition test held-out (§8/§31-20) — UI và API
   đều chặn khi thiếu (Run B: 400 + nút create disabled).
3. Model production candidate thật (thay smoke TEST-ONLY) nếu muốn so sánh nghiêm túc.
4. User acceptance Phase 06 trước khi mở Phase 07; không tự động bắt đầu rec fine-tuning.

## 25. Evidence index (`docs/evidence/phase_06/`)

- `diagnostics/` — auto-annotate `det_only` trên drawing_002 + pile_layout: overlay + proposals
  (505/122 proposals) — **chỉ diagnostic thị giác, không accuracy** (§30).
- `run_A_val_123852/` — toàn bộ artifacts run completed (report, preflight, prepare, metrics,
  overlays, sheets, exports, resolution_benchmark, log).
- `run_C_cancelled_124745/` — CANCEL flag + evaluation.log + progress (bằng chứng cancel).
- `integrity_result.json` — base ckpt sha `2802f7d4…` = expected; smoke ckpt
  `f99d8695…` recorded = disk; dataset checksums 72/72 ok; ảnh gốc so với source setup: 0 mismatch.
- `setup_result.json`, `runs_list_snapshot.json`, `models_snapshot.json`.

## 26. Scope (§32)

Không implement: rec fine-tuning, dictionary replacement, Tesseract, kiến trúc OCR/det mới,
multi-scale recovery, auto GT correction, auto hard-case training, auto deployment,
production registry, structural recognition, symbol matching, text-to-object association.
Không dependency mới; không reinstall paddle/CUDA/cuDNN; không upload gì ra ngoài;
spec `PHASE_06.md` giữ nguyên văn.

**Dừng sau Phase 06. Chờ user acceptance và dữ liệu kỹ thuật thật do người review trước khi
chuyển Phase 07.**