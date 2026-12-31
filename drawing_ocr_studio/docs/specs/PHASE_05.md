# Phase 05 — Training (05C persistence/orchestration/API/UI + 05D export & verify)

> **RECONSTRUCTION.** Tài liệu này được viết lại (reconstruct) sau khi code đã hoàn thành,
> vì spec gốc của Phase 05 không được lưu. Nội dung mô tả đúng những gì đã cài đặt và
> đã kiểm chứng (83 backend tests, E2E smoke qua UI ngày 2026-12-30, xem
> `docs/evidence/phase_05c/E2E_EVIDENCE.md`). Các quyết định thiết kế chi tiết:
> `docs/DECISIONS.md`.

## 1. Mục tiêu & phạm vi

Fine-tune **PP-OCRv5_server_det** (DETECTION) trên ảnh vẽ kỹ thuật bằng
**PaddleOCR official repo** (pinned clone `finetune_OCR/PaddleOCR`, v3.8.0 @ 5cf92330)
chạy dưới dạng **subprocess** từ Python 3.12 global (có paddlepaddle-gpu 3.2.2).

Ràng buộc cứng (từ các phase trước, vẫn giữ nguyên):

- Backend FastAPI (venv riêng) **không bao giờ import paddle**.
- Không sửa architecture/loss/transforms/optimizer của PaddleOCR official;
  chỉ cho phép **whitelist overrides** ở tầng config.
- Không nâng cấp paddle/CUDA/cuDNN; không tải gì ngoài base model đã duyệt.
- Ảnh gốc không bao giờ bị sửa; pipeline production không bị đụng.
- Smoke checkpoints **mãi mãi TEST-ONLY**, không thành production candidate.

Phase 05A (điều kiện môi trường, base model, sinh config) và 05B (smoke train
batch 1/2/4 trên GPU thật) đã hoàn thành trước đó — xem
`workspace/training_runs/_smoke_05b_batch*/`.

## 2. Kiến trúc

```
TrainingPage (/training)  ──HTTP──▶  routes_training.py
                                          │
                              TrainingOrchestrator (luồng nền + queue 1 run)
                                          │  subprocess (global python 3.12)
                                          ▼
                        PaddleOCR/tools/train.py -c config_run.yml
                                          │ stdout → train.log
                                          ▼
                        logparser → metrics/checkpoints → DB (TrainingRun/TrainingEvent)
                                          │
                        05D: tools/export_model.py + tools/infer_det.py (subprocess)
                                          ▼
                        export/inference_model + det_validation + export_report.json
```

Module mới trong `backend/training/`:

| Module | Vai trò |
|---|---|
| `orchestrator.py` | Queue + worker thread, vòng đời run, sinh synthetic data, spawn train.py, pump log, phát hiện checkpoint, best selection, manifest.json, preflight, recovery sau restart |
| `logparser.py` | Parse các dòng log ppocr thật: progress/eval/best/save/error (regex đã verify với log 05B) |
| `synthetic.py` | Sinh dataset tổng hợp TEST-ONLY theo layout official (`images/syn_XXX.png` + `train/val/test.txt`), mặc định 6 train / 2 val |
| `gpulock.py` | File lock chống 2 tiến trình training cùng lúc; stale-steal qua pid-liveness (ctypes OpenProcess) |
| `export.py` | 05D: export inference model + verify bằng infer_det.py trên fixtures, ghi export_report.json |
| `environment.py`, `base_models.py`, `config_gen.py`, `runs.py` | Từ 05A (env probe, base model SHA256, sinh config từ base yml + overrides) |

DB (`backend/database/models.py`):

- `TrainingRun`: run_id (unique), kind `smoke|real`, status
  `created|queued|running|completed|failed|cancelled`, `test_only`, dataset tham chiếu,
  run_dir, overrides/config_info/process_info (JSON), epoch/global_step/batch/lr/loss/ips/eta,
  metrics_latest/metrics_history, best_checkpoint, checkpoints[], gpu_stats, duration_s,
  cancel_requested, error, authorization, resumed_from, export_info, timestamps.
- `TrainingEvent`: log sự kiện theo run (level, message, ts), FK cascade.
- `SCHEMA_VERSION` 3 → 4, migration **additive** qua `create_all` (tự backup DB cũ).

## 3. Vòng đời run (state machine)

```
created → queued → running → completed
                          ↘ failed (lỗi subprocess / bị interrupt / cancel)
              ↘ cancelled (stop khi đang chạy: cancel_requested + terminate)
```

- **Recovery**: lúc backend khởi động, mọi run `queued|running` bị đánh dấu
  `failed` ("interrupted by backend restart") — không có run mồ côi chạy ngầm.
- **Resume**: tạo run follow-up mới với `Global.pretrained_model` = checkpoint
  best/latest của run cũ + `resumed_from` ghi lại run_id cũ. Không ghi đè run cũ.
- **Stop**: đặt `cancel_requested`, orchestrator `terminate()` process; trạng thái cuối `cancelled`.

## 4. Run directory layout

```
workspace/training_runs/<run_id>/
    config_base.yml        # base official (copy từ repo configs)
    config_run.yml         # base + overrides whitelist đã áp dụng
    overrides.json         # whitelist overrides user chọn
    synthetic_dataset.json # (chỉ smoke) thông tin dataset tổng hợp TEST-ONLY
    data/det/…             # (chỉ smoke) images + train.txt/val.txt/test.txt
    train.log              # stdout+stderr thật của train.py
    manifest.json          # orchestrator ghi sau khi subprocess kết thúc
    output/                # checkpoint official: latest.pdparams, iter_epoch_N.*,
                           # best_accuracy.*, best_model/model.*
    export/                # (05D) inference_model/, det_validation/, export_report.json,
                           # export.log, infer.log, fixtures.txt, TEST_ONLY.txt (smoke)
```

`run_id` = `smoke_<timestamp>_<6hex>` hoặc `real_<timestamp>_<6hex>`.

## 5. API (`/api/training`, routes_training.py)

| Endpoint | Mô tả |
|---|---|
| `GET /health` | (main.py) version 0.5.0, phase-05 |
| `GET /environment` | python/paddle/GPU/repo/disk (cache 300 s) |
| `GET /base-models` | danh sách base model + sha256 + trạng thái verify |
| `GET /dataset-options` | dataset versions đã export (cho real run) |
| `GET /presets` | `TRAINING_UI_SCHEMA`: tham số editable / system-injected / unsupported |
| `POST /preflight` | dry-run kiểm tra trên run tạm **không ghi DB** (smoke hoặc real gate) |
| `POST /runs` / `POST /smoke` | tạo run (real yêu cầu `authorization`) |
| `GET /runs`, `GET /runs/{id}` | list / chi tiết run |
| `GET /runs/{id}/logs?tail=N`, `GET /runs/{id}/events`, `GET /runs/{id}/files?rel=` | log/events/file trong run_dir (chống path traversal) |
| `POST /runs/{id}/start\|stop\|resume` | điều khiển |
| `POST /runs/{id}/export-inference` | chạy 05D nền; poll `export_info.status` (running/ok/failed) |
| `POST /runs/{id}/open-folder` | mở run_dir trong Explorer |

**Whitelist overrides** (chỉ các key này được đổi; còn lại official, cố định):
`Global.epoch_num`, `Global.save_epoch_step`, `Global.eval_batch_step`,
`Global.print_batch_step`, `Train.loader.batch_size_per_card`,
`Train.loader.num_workers`, `Train.loader.shuffle`, `Train.loader.drop_last`,
`Global.use_gpu`, `Global.debug`. System-injected (không sửa được): data dirs,
label file lists, `Global.save_model_dir`, `Global.save_res_path`,
`Global.pretrained_model`, `Global.distributed=False`.

## 6. Cổng an toàn real-run (05C)

Real fine-tune **chỉ** chạy khi đủ cả:

1. Bản ghi `authorization` rõ ràng khi tạo run (UI: 2 checkbox xác nhận + ghi chú);
2. Dataset version đã export tồn tại, có nhãn `det` không rỗng;
3. `validation_report` của export không có `blocking_errors`;
4. Preflight PASS (base model SHA256 ok, GPU lock free, disk ≥ 3 GiB, …);
5. Cảnh báo batch an toàn: batch > 2 trên GPU 8 GB là non-blocking warning
   (evidence 05B: peak 4518/5537/7872 MiB ở batch 1/2/4) — hiện trên UI.

## 7. Phase 05D — export & verify inference

`POST /runs/{id}/export-inference` (chỉ run `completed`):

1. `resolve_checkpoint`: checkpoint yêu cầu > `best_checkpoint` > `latest.pdparams`.
2. Subprocess `tools/export_model.py -c config_run.yml -o Global.save_inference_dir=<export>/inference_model Global.pretrained_model=<ckpt>`
   → kiểm tra artifact `*.pdiparams` + `*.pdmodel`/`*.json` tồn tại và không rỗng.
   **Lưu ý:** key `-o` phải là `Global.` (viết hoa) — `tools/program.py:merge_config`
   so khớp exact với keys của config (bug đã gặp và sửa trong E2E, xem DECISIONS.md).
3. Subprocess `tools/infer_det.py -c config_run.yml -o Global.pretrained_model=<ckpt> Global.infer_img=<fixtures.txt> Global.save_res_path=<export>/det_validation/pred.txt`
   → parse TSV `file\t[{transcription, points}]` (polygon **toạ độ gốc**, kiểm tra
   bounds ±6 px, ≥ 3 điểm), vẽ overlay lên fixture.
4. Ghi `export/export_report.json` (checkpoint sha256/size, từng fixture: ok, số box,
   polygon toạ độ gốc) + `TEST_ONLY.txt` cho smoke run.
5. **Fixtures**: id ảnh chỉ định từ UI > ảnh val-split của dataset (real) > ảnh synthetic (smoke).

UI hiển thị: "✓ Export OK · N polygon hợp lệ trên M fixture" + link report.

## 8. UI (TrainingPage `/training`)

- Panel môi trường + base model (nút Verify SHA256).
- Form tạo run: radio smoke/real; các tham số whitelist (default smoke: epoch 1,
  save 1, eval [0,2], print 1, batch 1, workers 0); collapsible "tham số hệ thống
  tự động & mục không hỗ trợ"; nút Preflight + Chạy smoke test.
- Real gate: chọn dataset version + 2 checkbox xác nhận + ghi chú bắt buộc.
- Bảng runs + detail panel: metrics grid (epoch/step/loss/lr/hmean/precision/recall/
  GPU peak/duration), checkpoints (best + bảng), nút Export 05D + kết quả,
  log viewer train.log (poll 2 s, tail 400 dòng, autoscroll), events,
  Start/Stop/Resume/Mở thư mục. Poll detail 1.5 s khi có run active.
- Điều hướng: nút "Training" ở ProjectsPage và DatasetBuilderPage; route `/training`.

## 9. Kiểm chứng

- **Tests**: 83 backend (60 cũ giữ nguyên + 23 mới: logparser trên dòng log 05B thật,
  gpulock acquire/release/stale-steal, gate override/kind/authorization, lifecycle smoke
  E2E qua fake worker replay đúng log 05B, failure/stop/resume/stale recovery, preflight,
  `_parse_pred_txt`, `resolve_checkpoint`, export contract, API TestClient) + 14 vitest frontend.
- **E2E qua UI** (2026-12-30, workspace cô lập `workspace_e2e/`, port 8081, GPU thật):
  preflight PASS → smoke run completed (8.6 s, epoch 1, step 5, hmean 0 đúng kỳ vọng
  synthetic, 4 checkpoints, log 170 dòng thật) → export 05D OK (inference.pdiparams +
  pred.txt polygon toạ độ gốc + overlay + report). Evidence: `docs/evidence/phase_05c/`.

## 10. Phân định trạng thái (không được phép lẫn lộn)

| Mốc | Trạng thái |
|---|---|
| Software-complete 05C+05D | ✅ Code + tests + UI hoàn chỉnh, E2E chạy thật qua UI |
| Smoke-complete | ✅ Smoke E2E pass trên GPU thật (hmean=0 là đúng kỳ vọng dữ liệu tổng hợp, không phải tín hiệu chất lượng) |
| Real-ready | ⏸ Chưa — cần dataset DET geometry-confirmed + export immutable + validation pass + authorization rõ ràng từ user |
| Real-complete | ❌ Không tuyên bố |