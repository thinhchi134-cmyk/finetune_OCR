# DECISIONS — Drawing OCR Training Studio

Ghi lại các quyết định thiết kế quan trọng (kèm lý do), newest-first trong mỗi mục.
Ngày theo ngày làm việc 2026-12.

## Phase 05 (training) — 2026-12-30

### D5-1. Spec 05 viết lại sau khi code xong (RECONSTRUCTION)
Spec gốc của Phase 05 không được lưu trước khi triển khai; user đã đồng ý cho triển khai
theo nội dung message và dựng lại spec. `docs/specs/PHASE_05.md` ghi rõ nhãn RECONSTRUCTION
để không bị hiểu là spec gốc.

### D5-2. Toàn bộ paddle chạy qua subprocess, không bao giờ import trong backend
Backend venv không có paddle và không được thêm. Training/export/inference đều là
subprocess với `training_python` = global Python 3.12.10 (paddlepaddle-gpu 3.2.2),
`stdin=DEVNULL`, `PYTHONIOENCODING=utf-8`, stdout+stderr → `train.log`/`export.log`.
Lý do: cô lập venv Studio, tránh xung đột ABI, giữ đúng ràng buộc user duyệt từ trước.

### D5-3. Chỉ whitelist overrides; kiến trúc/loss/optimizer/transforms official bất biến
Các key `-o` cho phép: epoch_num, save_epoch_step, eval_batch_step, print_batch_step,
batch_size_per_card, num_workers, shuffle, drop_last, use_gpu, debug. System-injected:
data dirs, label file lists, save_model_dir, save_res_path, pretrained_model,
distributed=False. UI liệt kê 3 nhóm (editable/system/unsupported) qua `GET /presets`
để user thấy rõ cái gì không đổi được.

### D5-4. GPU stats lấy từ log train.py, không sampler nvidia-smi
`max_mem_reserved/max_mem_allocated` trong dòng progress của ppocr là nguồn số liệu
GPU peak (đã verify regex với log 05B thật). Lý do: không phụ thuộc tool ngoài, không
race với tiến trình khác, đúng giá trị paddle tự báo. (05B dùng nvidia-smi sampler;
05C dùng log-based — khác biệt này có chủ đích.)

### D5-5. GPU lock = file lock + stale-steal qua pid-liveness
`gpulock.py`: `O_CREAT|O_EXCL` trên file lock; nếu lock còn mà pid đã chết
(ctypes OpenProcess trên Windows) thì steal. Orchestrator vẫn enforcing đơn run active
bằng queue — lock là lớp bảo vệ thứ hai cho tiến trình ngoài Studio.

### D5-6. Transform-preview subprocess loại khỏi phạm vi 05C
Bản nháp ý tưởng có mục preview transforms; yêu cầu chính thức của user không có.
Không cài để giữ phạm vi đúng; có thể bổ sung sau nếu cần (Phase 06+).

### D5-7. Real-run gate cứng ở 2 lớp: tạo run + preflight
Tạo real run yêu cầu bản ghi `authorization` (UI: 2 checkbox + ghi chú); preflight
kiểm tra dataset tồn tại, nhãn det không rỗng, validation_report không blocking errors,
base model SHA256, GPU lock, disk ≥ 3 GiB. Preflight endpoint là dry-run trên run tạm
in-memory — không ghi DB, không sinh dữ liệu.

### D5-8. Safe batch ≤ 2 trên GPU 8 GB là cảnh báo non-blocking
Evidence 05B: peak 4518 (b1) / 5537 (b2) / 7872 (b4) MiB. Preflight + UI hiện warning
khi batch > 2 thay vì chặn — user được quyền quyết, nhưng bị cảnh báo rõ.

### D5-9. Resume = run follow-up mới, không ghi đè
`POST /runs/{id}/resume` tạo run mới với `Global.pretrained_model` = best/latest ckpt
của run cũ + `resumed_from` = run_id cũ. Giữ toàn bộ lịch sử và checkpoint gốc.

### D5-10. Recovery: queued/running → failed khi backend restart
Không có run mồ côi; sự kiện "interrupted by backend restart" ghi vào TrainingEvent.
Simple hơn nhiều so với attempt resume tự động, đúng đặc thù local single-user.

### D5-11. 05D export/verify: CLI chính xác đã kiểm chứng
- Export: `tools/export_model.py -c config_run.yml -o Global.save_inference_dir=<dir> Global.pretrained_model=<ckpt>`.
- Verify: `tools/infer_det.py -c config_run.yml -o Global.pretrained_model=<ckpt> Global.infer_img=<fixtures.txt> Global.save_res_path=<pred.txt>`;
  pred là TSV `file\t[{transcription,points}]`, polygon toạ độ gốc.
- **Case-sensitivity**: `tools/program.py:merge_config` assert key đầu phải khớp exact
  với keys config → bắt buộc `Global.` (viết hoa G). E2E attempt 1 fail vì `global.`;
  đã sửa 5 chỗ trong `backend/training/export.py` (2026-12-30) và verify lại OK.
- Fixture resolution: id ảnh user chọn > ảnh val-split dataset (real) > ảnh synthetic (smoke).
- Export chỉ cho run `completed`; smoke export luôn kèm `TEST_ONLY.txt`.

### D5-12. Schema v4 additive
`TrainingRun` + `TrainingEvent` thêm bằng `create_all` (additive), SCHEMA_VERSION 3→4,
tự backup DB trước khi migrate — đúng chuẩn migration additive các phase trước.

### D5-13. E2E convention: workspace cô lập + port riêng
E2E 05C/05D chạy trên `workspace_e2e/` + `STUDIO_PORT=8081` để không đụng
studio.db production. Base model phải nằm ở `<workspace>/training_runs/_base_models/`
(`base_models_dir` nằm dưới `training_runs_dir`) — lần đầu copy nhầm cấp nên UI báo
`missing`, đã sửa bằng cách move đúng chỗ.

### D5-14. Smoke metrics không phải tín hiệu chất lượng
hmean=0 trên synthetic là **đúng kỳ vọng** (ảnh tổng hợp, 1 epoch). UI hiển thị ghi chú
ràng buộc bên cạnh best metric; export report smoke luôn TEST-ONLY; smoke checkpoint
không bao giờ được promote thành production candidate.

## Phase 06 — Evaluation (quyết định 2026-12-30)

### D6-1. Evaluator official là nguồn metrics duy nhất; adapter thuần Python chỉ để chẩn đoán
`DetectionIoUEvaluator` (ppocr/metrics/eval_det_iou.py) tính metric chính trong worker.
`backend/evaluation/matching.py:official_reproduce` là adapter thuần Python (backend venv
không có shapely/pyclipper) tái hiện từng quyết định matching để persist pairs/evidence;
parity xác minh bằng `scripts/phase06_evaluator_parity.py` chạy trong môi trường worker
(10/10 fixture OK). Adapter KHÔNG bao giờ trộn vào metric official.

### D6-2. Parity script phát hiện khác biệt zero-denominator thật của official
`evaluate_image` (per-image): tổng GT=0 → recall=1. `combine_results` (aggregate):
tổng GT=0 → **recall=0**. `aggregate_official` phải theo quy tắc aggregate (đã sửa và
parity OK). Đây chính là lý do bắt buộc có parity script thay vì chỉ suy đoán.

### D6-3. Worker subprocess + paddle.inference API chuẩn paddle 3.x
Worker (`scripts/phase06_eval_worker.py`) chạy global py312, backend không import paddle.
`predictor.run()` nhận **LIST tensor** (không phải dict) và input phải có chiều batch
(NCHW). DBPostProcess nhận `{"maps": out}` + `shape_list=[[src_h,src_w,ratio_h,ratio_w]]`.
`detection_score=null` — v3.8.0 DBPostProcess không exposed score.

### D6-4. Preprocessing tái hiện exact DetResizeForTest type0 + NormalizeImage
`int()` truncating rồi làm tròn bội 32 (min 32), `max_side_limit=4000`, limit_type
min/max/resize_long; NormalizeImage `/255 → mean [0.485,0.456,0.406] → std [0.229,0.224,0.225]`
→ CHW. `native` = không resize + zero-pad bội 32 (ghi rõ pad vào artifact).

### D6-5. Postprocess params explicit trong frozen config; models tuần tự
thresh/box_thresh/unclip_ratio/box_type nằm trong eval_config (traceable), không parse từ
yml. Mỗi model một predictor, giải phóng trước model kế tiếp (§12). Worker chỉ tiêu thụ
inference model; prepare-export cho model dạng checkpoint là việc của orchestrator (06D).

### D6-6. Contact sheets: FP luôn có sheet riêng; sheet diagnostic là lớp bổ sung
Mọi prediction unmatched (FP) vào sheet `false_positive`; các category chẩn đoán
(partial/duplicate/split/merged/localization/uncertain) sinh sheet riêng bên cạnh (§22).

### D6-7. Hard-case queue là công cụ review con người
`hard_cases.json` ưu tiên missed-by-all → regression vs baseline → small-text →
repeated diagnostics → split/merge → uncertain; preserve provenance; không tự sửa
annotation, không biến prediction thành label, không thêm data vào train partition (§23).

### D6-8. Machine state của evaluation run: preflight fail → `blocked`, runtime error → `failed`
Run đi qua `created → queued → preflight → (worker stages) → completed|failed|cancelled`.
Preflight gating (config/dataset eligibility/contamination/test-authorization/artifacts)
fail → **`blocked`** (user sửa xong bấm Start để chạy lại — `start_run` chỉ nhận
`created`/`blocked`). Lỗi runtime (prepare-export, GPU lock contention, launch, worker
crash/exit≠0) → **`failed`** kèm log tail. Backend restart while active → recovery đánh
dấu **`failed` "interrupted by backend restart"**; `created`/`blocked` giữ nguyên để start lại.
Cancel = file `CANCEL` trong run_dir + `cancel_requested` + grace 120 s rồi terminate;
exit 130 hoặc cancel_requested → `cancelled` (không bao giờ báo completed — §25).

### D6-9. `model_dir_name`: mọi thư mục artifact dùng id đã sanitize
Registry id chứa `:` (`ft:<run_id>`, `pretrained:<name>`) — Windows cấm `:` trong path.
`contracts.model_dir_name()` (`re.sub(r"[^A-Za-z0-9_.-]+", "_", id)`) là quy tắc duy nhất
cho thư mục artifact (worker: `models/<dir>/`, `resolution_benchmark/<dir>/`; orchestrator
đọc error_registry/per_image/overlays; prepare cache dùng cùng regex). Report/DB/UI luôn
giữ **registry id gốc**; chỉ path mới dùng dạng sanitize. (Bug tìm thấy khi review worker:
4 site dùng raw model_id → OSError trên Windows; self-test không bắt được vì id thử nghiệm
không có `:`.)

### D6-10. Prepare-export cache theo sha256; worker chỉ nhận inference model
Model checkpoint-only (base pretrained chính thức) được export qua `tools/export_model.py`
subprocess (global python, cwd=repo, `PYTHONIOENCODING=utf-8`, timeout 1200 s) vào
`evaluation_runs/_models/<safe_id>/`, cache key = sha256 checkpoint (`prepared.json`);
stale cache tự re-export. Phase 05 export chỉ verify artifacts (`inference.json` +
`inference.pdiparams` non-empty). Prepare fail → run `failed`, không bao giờ fallback
bằng artifact tự chế (§20). Worker luôn nhận `inference_dir` trỏ inference model.

### D6-11. OCR annotation job cũng giữ shared GPU lock (§25 mutual exclusion)
`OcrJobManager._run_item` giờ: chờ lock (`_acquire_gpu_lock`, owner `ocr:<job_id>`,
abort khi job cancelled/shutdown, re-check sau khi acquire) → giữ lock suốt job →
release trong finally. Cùng file lock `training_runs/.gpu_lock` với training/evaluation
→ ba loại GPU-heavy job không đồng thời. Job `recognize_one` (không có row `ocr_jobs`)
được coi như hợp lệ (chỉ skip khi row tồn tại và `cancelled`) — parity với
`already_cancelled` check cũ.

### D6-12. Schema v5 additive: `evaluation_runs` + `evaluation_events`
`EvaluationRun` mang frozen config + `config_hash` (so sánh run), `models` = full registry
entries (UI/prepare không cần discover lại), `authorization` (test partition), progress
mirror từ `progress.json` (backend poll ~1 s, không để worker ghi DB).
`EvaluationEvent.run_id` là FK → `evaluation_runs.id` (uuid), **không phải** tên thư mục
run. Migration additive qua `create_all` + backup `studio.db.bak-v5-<stamp>` (SCHEMA_VERSION 5).

### D6-13. Mọi override cho `tools/program.py` phải nằm trong MỘT cờ `-o`
`ArgsParser` của PaddleOCR khai báo `-o` với `nargs="+"`; truyền hai cờ `-o` riêng lẻ
(`-o Global.save_inference_dir=… -o Global.pretrained_model=…`) khiến argparse **chỉ giữ
lần cuối** → `save_path=None` → `export_model.py` crash (run `eval_20261230_123719` failed).
`backend/evaluation/prepare.py` giờ ghép tất cả override vào một `-o`
(`"-o", "Global.save_inference_dir=<dir>", "Global.pretrained_model=<ckpt>"`); regression
test `test_prepare_export_single_o_flag` trong `tests/test_evaluation_06d.py`. Run failed
cũ được giữ lại trong history làm bằng chứng failure handling.

### D6-14. `hard_cases.json` là dict envelope — consumer phải lặp `cases`
Worker ghi `{note, generated_utc, total, cases: [...]}`; `orchestrator.export_hard_cases`
trước đây lặp key của dict → `AttributeError: 'str' object has no attribute 'get'` (500 khi
export CSV). Sửa: trích `cases_list` rồi mới export; `tests/fake_eval_worker.py` cũng ghi
đúng envelope thật để test bám production. Route đọc key `format` (không phải `fmt`).

### D6-15. Error registry chỉ chứa lỗi mơ hồ hình học; det-only export cần kèm rec
- `matching.classify_diagnostics` **cố ý** không đưa FN thuần vào error registry (chỉ
  split/merge/duplicate/partial/localization/uncertain — category có metadata để review);
  FN thuần đi qua overlay `05_false_negatives`, contact sheets và hard-case queue.
  Registry rỗng với FN=4 là hành vi thiết kế, không phải bug.
- Exporter Phase 04 `_verify_integrity` kiểm tra `rec/{split}.txt` **vô điều kiện** → dataset
  det-only không bao giờ pass verification. Workaround hiện hành: export với types
  `["det","rec"]`. (Không sửa exporter trong Phase 06 — ngoài phạm vi.)
- Ghi nhận thêm (không sửa): `GET /api/datasets/dictionary` bị route
  `/api/datasets/{dataset_id}` che → 404; lỗi route-order có sẵn từ trước Phase 06.
- **Phase 06F superseded**: hai mục "không sửa" ở trên đã được sửa (D6-16 exporter gating,
  D6-17 route order); mục registry-FN được mở rộng thành full TP/FP/FN có `status` (D6-20).
  Workaround "phải export kèm rec" không còn cần thiết.

### D6-16. Det-only export không yêu cầu artifact rec (06F item 1)
- `_verify_integrity(..., types)` trong `backend/datasets/exporter.py`: các kiểm tra
  `rec/{split}.txt`, rec dictionary, unsupported_characters chỉ chạy khi `"rec" in types`.
  Export det-only → `dictionary=[]` và báo cáo unsupported ghi note "rec not exported
  (det-only)". Integrity của det-only pass mà không cần model rec.
- Regression test: `test_export_det_only_needs_no_rec_artifacts` (tests/test_datasets.py).

### D6-17. Route tĩnh phải khai báo trước route tham số (06F item 2)
- FastAPI khớp route theo thứ tự khai báo: `/api/datasets/dictionary` và
  `/api/datasets/dictionary/compatibility` được đưa lên TRƯỚC `/api/datasets/{dataset_id}`
  trong `backend/api/routes_datasets.py`. Lỗi 404 có sẵn từ trước Phase 06 (ghi ở D6-15)
  được sửa; regression test `test_dictionary_route_not_shadowed_by_dataset_id`.

### D6-18. Hai semantics resume: full resume chính thức vs "Continue from weights" (06F item 3)
- `load_model` (PaddleOCR `ppocr/utils/save_load.py:66-196`) phân nhánh **loại trừ nhau**:
  `Global.checkpoints` (prefix, không đuôi) khôi phục weights + optimizer (`.pdopt`) +
  epoch (`.states`) — full resume thật; `elif Global.pretrained_model` chỉ khởi tạo weights.
  Save side của Studio luôn ghi đủ `.pdopt`/`.states` cạnh `.pdparams`.
- `resume_override_for(checkpoint_path)` trong orchestrator chọn theo sibling có mặt:
  có `.pdopt`/`.states` → `{"Global.checkpoints": prefix}` (kind `full`); không →
  `{"Global.pretrained_model": ...}` (kind `weights_only`, UI dán nhãn **"Continue from
  weights"** — không tuyên bố khôi phục optimizer/epoch).
- `config_gen.ALLOWED_OVERRIDES` thêm `Global.checkpoints` với validator `_checkpoint_prefix`:
  giá trị phải là prefix trần (không kết thúc `.pdparams`/`.pdopt`/`.states` — load_model tự
  nối đuôi) và phải tồn tại `<prefix>.pdparams`.
- URL backbone `pretrained_model` còn lại trong base config KHÔNG phải xung đột: load_model
  cho nhánh checkpoints ưu tiên (`elif`), URL bị bỏ qua khi full resume.
- Verification GPU thật: `test_stop_midrun_and_resume_official_checkpoint` (slow) passed —
  resume run completed qua nhánh checkpoints (log "resume from", không "train from scratch").
  Unit cover cả 2 nhánh + validation không cần GPU.

### D6-19. Hard-case queue: một slot cho mỗi (image, GT index) (06F item 6)
- Nguyên nhân "4 GT missed → 5 review cases" (Run A): 4 case priority-1
  `missed_by_all_models` + 1 case priority-3 `small_text_failure` TRÙNG `gt_index`
  (thanh nhỏ h=14 đã có case p1).
- `build_hard_cases` sửa: `seen_gt` chặn re-queue qua p1/p2/p3; small-text trở thành
  **evidence** của case p1 (`small_text: true`, `small_text_threshold_px: 16`) thay vì case
  riêng; p4–p6 dedup theo `(category, image_id, model_ids)`, evidence mang `count`.
- Run E cùng dữ liệu: total=4 (trước đây 5). Test: tests/test_evaluation_06f.py (3 test).

### D6-20. Error registry giữ TOÀN BỘ record TP/FP/FN có `status` (06F item 5)
- Worker ghi một record cho mỗi gt/pred item: `status` ∈ {tp, fp, fn, ignore, invalid} suy
  ra từ repro indices (`pairs`, `gt_ignore_indices`, `dontcare_pred_indices`,
  `invalid_gt_indices`, `invalid_pred_indices`) + merge categories/evidence từ diagnostics.
  Error explorer (UI) vì thế truy cập được MỌI record official TP/FP/FN kèm geometry
  diagnostics, không chỉ lỗi mơ hồ hình học như D6-15 ghi nhận.
- UI: status chip màu + bộ lọc status kèm số đếm (EvaluationPage ErrorsPanel).
- E2E Run E: registry 4 record `fn` cho 4 GT của ảnh val; API `/errors` trả đủ kèm status.

### D6-21. Resolution benchmark tự khai báo đủ trường suy ra (06F item 7)
- Mỗi dòng benchmark trong `resolution_benchmark/<model>/results.json` (+ CSV mirror) ghi rõ:
  `requested_resolution` (giá trị user yêu cầu, gồm `"native"`), `resize_policy`,
  `max_side_limit`, `tensor_dims_seen` (kích thước tensor thực tế fed vào predictor),
  `effective_resize_scale_mean`. Một dòng không bao giờ bị đọc nhầm là "đã đánh giá ở
  resolution X" trong khi tensor thực tế khác X.
- Run E: 960 → [[960, 1280]] scale 2.0 · 1920 → [[1920, 2560]] scale 4.0 ·
  native → [[480, 640]] scale 1.0 (policy `min`).

### D6-22. `ann_code` chỉ unique trong project: crop scope theo image, CRUD dùng internal id, code mơ hồ → 409
- Phát hiện khi user chạy thật (2026-12-30): workspace có 2 project (demo 571 anns +
  "drawing" 355 anns), cả hai đều có `ann-000001…`. Các endpoint resolve
  `ann_code` **toàn cục** với `.first()`:
  - `GET /api/images/{id}/crop` → 404 "Annotation not found for this image" cho
    MỌI annotation của project sau (297/926 preview broken trong UI);
  - `PUT`/`DELETE /api/annotations/{code}` + OCR `review`/`recognize` → ghi/xóa nhầm
    annotation của project trước (bằng chứng: ann demo `ann-000348` bị update hôm đó
    trong khi user thao tác trên project "drawing").
- Sửa (root cause, không đổi contract export):
  - `services/annotations.find_annotations(db, ref, *, image_id=None)`: internal PK
    trước, rồi `ann_code` (scope theo image khi biết); trả về DANH SÁCH để route quyết
    định — không bao giờ `.first()` im lặng.
  - Crop: resolve scope theo `image.id` của URL (code trùng giữa projects không bao giờ
    trùng trong một image) → preview luôn đúng.
  - PUT/DELETE/review/recognize: `len(matches) > 1` → **409** "ambiguous … use the
    internal id" (không ghi nhầm); internal id luôn resolve chính xác.
  - `AnnotationOut` thêm field `id` (internal PK, additive — master JSON export giữ
    `annotation_id = ann_code` làm định danh ổn định); frontend dùng `ann.id` cho
    mọi call CRUD (store flush update/delete, inspector crop/review/recognize),
    giữ `annotation_id` làm UI key/label.
- Regression: `tests/test_annotation_resolution.py` (7 test: crop image-scoped,
  PUT/DELETE đúng project, 409 khi mơ hồ, tương thích single-project). Verify trên
  workspace thật: 926/926 crop = 200 (trước: 297 fail); suite 140 passed.

### D6-23. Rectified crop: ordering chống xoay ±45° + dedup vertex trùng + fallback minAreaRect
- Phát hiện khi user chạy thật (2026-12-30): preview "Rectified crop" trắng trơn ở
  polygon xoay ~45° (ann-001166) dù vùng ảnh có chữ/thanh. Hai nguyên nhân:
  1. `_order_points` cũ (sum/diff kinh điển) **thoái hóa tại ±45°**: 2 cặp đỉnh đối
     diện có sum (và diff) gần bằng nhau → 2 slot trùng 1 điểm → perspective transform
     suy biến → crop trắng (mean 250.4). Text kỹ thuật xoay 45° rất phổ biến trong
     bản vẽ → 56/1252 annotation bị broken.
  2. **53 annotation có vertex trùng nhau** (<0.5px, toàn bộ project "drawing",
     source `ocr` — ví dụ ann-000234 lưu tam giác thành 4 điểm với 2 đỉnh giống hệt)
     → warp suy biến tương tự. Đây là vấn đề data từ pipeline OCR/import (chưa sửa
     nguồn — crop giờ tự chống chịu; cần gate geometry bắt lỗi zero-length edge là
     việc riêng).
- Sửa trong `backend/services/crop.py`:
  - `_order_points`: sort theo **góc quanh centroid** (chu trình đơn giản với quad lồi
    tại MỌI góc xoay) rồi roll để bắt đầu từ đỉnh có `x+y` nhỏ nhất; hướng chu trình
    khớp dst rectangle → warp là rotation+scale thuần, không mirror.
  - `polygon_to_quad`: dedup vertex gần trùng; 4 điểm lồi → giữ quad gốc (rectify
    perspective thật); còn lại (concave, 3 điểm, >4 điểm) → `minAreaRect`;
    <3 điểm distinct → `ValueError` → endpoint trả **422** (thay vì 200-trắng/500).
- Verify trên workspace thật: 56/56 crop từng broken giờ có content (0 còn trắng sai);
  ann-001166 → crop 90×29 non-white 31%. Test: `tests/test_crop_service.py` (9 test,
  fixture là polygon thật của ann-001166/ann-000234; testold-heuristic chứng minh
  fixture bắt đúng bug cũ). Suite: 149 passed, 3 deselected.

### D6-24. Auto-OCR chọn detection model per-job qua model registry (Phase 06G-lite)
- Bối cảnh: trước nút này model det/rec của Auto-OCR chỉ đến từ
  `configs/app_config.json` toàn cục; muốn test model finetune phải swap
  `model_root` (xem phần trước). Người dùng yêu cầu làm "chính thức": chọn
  model ngay trên panel Auto-annotate, per-job.
- Thiết kế: payload job nhận thêm `det_model` (registry model_id, vd
  `ft:<run_id>`); `ocr_jobs.resolve_det_model()` resolve qua
  `evaluation/models_registry.discover_models` → trả `{model_id, model_dir,
  model_name, test_only}`; worker nhận `det_model_dir` tuyệt đối (ưu tiên
  hơn `model_root/<tên>`), **cache key predictor phải chứa dir** để đổi
  model trong cùng process không dính predictor cũ; provenance annotation
  ghi thêm `det_model_ref` + `det_test_only`.
- Ràng buộc paddlex 3.8.0 (đã đọc source, quyết định thiết kế):
  - `create_predictor` tra predictor binding registry **theo `model_name`**
    → tên truyền phải là tên kiến trúc chính thức đã đăng ký; export finetune
    giữ `Global.model_name: PP-OCRv5_server_det` trong `inference.yml` nên
    `model_name` giữ nguyên, chỉ **đổi thư mục weights**.
  - `resolve_model_name` đòi `Global.model_name` trong dir khớp `model_name`
    truyền vào → folder không được đổi tên bên trong.
  - `load_model_config` chỉ đọc `inference.yml` → export 05D
    (`inference.json+pdiparams+yml`) là drop-in; `config.json` trong cache
    chính thức là thừa.
- Validate tại route: ref unknown / non-det / `needs_prepare_export` /
  thiếu export dir → `ValueError` → **400**, và resolve xảy ra TRƯỚC khi
  tạo row OcrJob (không để job rác). UI: dropdown "Detection model" =
  official default + các export det (`model_type == 'det' &&
  !needs_prepare_export`), entry TEST-ONLY hiện chip + cảnh báo;
  pretrained checkpoint-only bị lọc (không chạy inference được).
- Phạm vi có chủ đích: chỉ DET. REC finetune (khi có) vướng char-dict
  (dict 18383 ký tự của studio vs dict đóng trong model rec chính thức) —
  điều tra riêng, không gộp.
- Verify GPU thật (workspace_e2e, server tạm 8084): job `det_only` với
  `ft:smoke_20261230_112100_088739` completed trên gpu:0 trong 12.8s;
  box detect khớp **chính xác** fixture 05D
  (`[[89,48],[283,48],[283,232],[89,232]]`, conf 0.837) trong khi model
  official cho 4 box khác trên cùng ảnh → chứng minh weights thật sự từ
  export; box ft bị dedup đúng (1 duplicate skipped) vì overlap box official.
  Ref unknown → 400 không để lại job row. UI dropdown kiểm bằng trình
  duyệt: đúng 2 option (official + smoke · TEST-ONLY). Suite: 159 passed
  (10 test mới `tests/test_auto_ocr_model_selection.py`), FE build + vitest OK.

### D6-25 — Từ điển nhận dạng mở rộng first-class (2026-12-31)

- Bối cảnh: dict official PP-OCRv5_server_rec (18383 ký tự, parse từ
  `inference.yml`) thiếu 14 chữ hoa Việt có dấu (À Â Đ Ấ Ầ Ằ Ặ Ế Ỉ Ị Ọ Ộ
  Ớ Ự) và **thiếu cả space ASCII U+0020** — dict chỉ có U+3000, được lưu
  dưới dạng plain scalar `\u3000` literal (quirk của export official; đã
  đối chiếu `yaml.safe_load` vs line-parser: 0 diff/18383 mục nên parser
  của studio faithful, không sửa). Project `drawing`: 208 lần gặp ký tự
  unsupported → 53 warning validate; các annotation đó bị chặn khỏi REC
  export (`eligibility.py` dict gate).
- Cơ chế: `POST /api/datasets/dictionary/materialize` `{project_ids}` →
  proposed_extension **append-only** (pretrained trước + ký tự mới sorted)
  ghi vào `workspace/dictionaries/vn_extended_<hash12>.txt`;
  validate/preview/export/summary nhận `dictionary: {mode:"imported",
  path}` qua payload; path imported bị giới hạn trong thư mục dictionaries
  (`dictmod.resolve_dictionary_path`, ngoài → 400) — browser không chỉ
  được file tùy ý trên server. `dataset-summary` nhận
  `?dictionary_path=` và báo `source: imported/pretrained`.
- Ký tự control (biên `str.splitlines()`: `\n \r \v \f \x1c-\x1e \x85
  U+2028 U+2029`) **loại khỏi extension** và báo riêng qua
  `unrepresentable_characters` — phát hiện thật: 3 annotation chứa U+000A
  từng tạo 2 dòng rỗng ảo trong file dict (18399→18398 khi round-trip);
  sau khi lọc: 15 ký tự thêm (space + 14 VN), 18398 dòng, 0 dòng rỗng.
  Warning U+000A còn lại là TRUNG THỰC (dict line-based không chứa được)
  → cần dọn transcription, không phải lỗi code.
- FE Dataset Builder: khối "Character dictionary" trong mục 2 — hiện
  compatibility (số lần gặp, codepoint, coverage), nút
  "Materialize extended dictionary (+N chars)", chip
  `extended · N chars (+M)`, nút "Use pretrained" để revert; cfg validate/
  preview/export tự nhét `dictionary` block; summary card hiện source/size.
- Verify dữ liệu thật (server tạm 8084, workspace thật): unsupported
  warnings 53→2 (2 còn lại = U+000A); summary `imported · 18398`. Tests
  mới `tests/test_extended_dictionary.py` (6): materialize append-only +
  idempotent, 409 khi không có ký tự mới, lọc control char, từ chối path
  ngoài dictionaries, export dùng dict mở rộng (manifest hash + label rec).
  Suite: 165 passed, 3 deselected; FE build + vitest 14 OK.
- **Rào cản còn lại (chờ quyết định của user)**: toàn bộ 1278 annotation
  reviewed của project `drawing` có `text_presence="unknown"` (Auto-OCR
  tạo với presence unknown theo thiết kế, `ocr_jobs.py:881`; user chỉ
  confirm geometry + transcription) → gate `text_presence != "text"` của
  `recognition_eligible` chặn TẤT CẢ trước cả dict gate → `eligible_rec=0`
  dù dict nào. Phương án: (a) endpoint+nút batch confirm presence cho
  các annotation đã reviewed (khuyến nghị — vẫn human-in-the-loop, một
  thao tác), (b) confirm từng cái bằng dropdown hiện có (1278 lần — không
  khả thi), (c) đổi semantics: transcription reviewed không rỗng ⇒
  presence=text (sửa spec Phase 04 §6). Chưa resolve thì REC export/
  fine-tune ra dataset rỗng.
- Lỗi nhỏ đã sửa trong lúc làm: `Settings.training_runs_dir` mất
  `return path` do edit nhầm (property trả None) — đã khôi phục + test
  lại; flake `test_evaluation_06d::test_lifecycle_completed` (pass khi
  chạy lẻ và khi chạy lại full suite).

### D6-26 — Batch-confirm text presence (2026-12-31)

- Bối cảnh: gate `recognition_eligible` đòi `text_presence == "text"`;
  Auto-OCR tạo annotation với presence `"unknown"` theo thiết kế
  (`ocr_jobs.py:881`) → **toàn bộ 1278 annotation reviewed** của project
  `drawing` bị chặn trước cả dict gate → `eligible_rec=0` → REC
  export/fine-tune sẽ rỗng. Project demo (annotation tạo tay,
  `routes_annotations.py:101` tự đặt presence=`"text"` khi có
  transcription) có 539 eligible — cross-check cơ chế đếm.
- Quyết định của user (hỏi trực tiếp): **batch endpoint + nút UI** —
  không đổi semantics spec, không click 1278 lần. Dọn `\n` trong
  3 transcription: user tự làm trong UI (không can thiệp DB).
- Cơ chế: `POST /api/projects/{pid}/confirm-presence` — chỉ điền
  presence=`"text"` cho annotation có: status≠rejected, không ignore,
  geometry reviewed, transcription reviewed, transcription không rỗng,
  presence ∈ {unknown, ""}; **không bao giờ ghi đè** lựa chọn hiện
  (text/non_text/ambiguous). Helper dùng chung
  `presence_confirm_skip_reason()` (services/annotations.py) — endpoint
  và summary dùng chung một tiêu chí. Response: `updated` + `skipped`
  theo reason; idempotent (gọi lần 2 → updated=0). 404 nếu project
  không tồn tại.
- `dataset-summary` thêm field `presence_unconfirmed_count`; FE
  Dataset Builder: nút **"Confirm text presence (N)"** trên mỗi summary
  card (chỉ hiện khi N>0) + `window.confirm` + reload summary sau khi
  confirm + message kết quả (updated + breakdown skipped).
- Verify: `tests/test_bulk_presence.py` (2 test, 9 annotation phủ đủ
  bucket a–i + idempotent + 404); suite **167 passed**; FE build +
  vitest OK. Live READ-ONLY trên workspace thật: drawing
  `presence_unconfirmed=1278` (đúng con số sẽ confirm), demo `=0`/
  `eligible_rec=539`. **Không** POST confirm lên DB thật — user tự bấm
  nút sau khi restart server (`run.ps1`, 8080) + Ctrl+F5.
- Ghi chú fixture test: annotation tạo tay kèm transcription lúc tạo
  sẽ có presence=`"text"` luôn — test phải mô phỏng flow thật (tạo rỗng
  → `set_transcription` khi review) mới ra presence unknown.

### D6-27 — Auto-repair polygon hỏng chặn export (2026-12-31)

- Vấn đề: `validate_geometry` chạy trên **mọi** annotation (kể cả
  rejected/ignored) → chỉ cần 1 polygon hỏng là **cả ảnh** bị loại khỏi
  export (`image_failed_validation`). Dữ liệu thật: 5 ảnh, 71 polygon —
  69× `polygon_self_intersection` (4 trang drawing: `14ef3db7`:5,
  `f6c354a4`:5, `04f1ac3c`:1, `f3aa617f`:58) + 2× `polygon_out_of_bounds`
  (demo `drawing_002.png`). Lỗi geometry **không** nằm trong
  `blocking_errors` top-level (chỉ per-image `blocked = errs+geom_errs`),
  nên dataset report trông như "0 blocking" dù 5 ảnh bị loại.
- Giải pháp: `services/polygon_repair.py` — chỉ đụng 2 reason
  `REPAIRABLE_REASONS = {polygon_self_intersection, polygon_out_of_bounds}`.
  Chuỗi chiến thuật: clamp đỉnh về `[0,w]×[0,h]` → `hull_refit` (sắp xếp
  lại đỉnh theo convex hull — giữ nguyên tập đỉnh gốc, sửa bowtie/nhiều
  đỉnh) → `bbox_refit` (bbox đỉnh đã clamp — khi hull suy biến, vd thẳng
  hàng). Vertex luôn bắt nguồn từ tập đỉnh gốc (clamp/hull/bbox) → **không
  bao giờ bịa đỉnh ngoài extent gốc**; kết quả phải qua `polygon_valid` +
  `not has_self_intersection`, không thì `unrepairable`. Reason khác
  (`polygon_zero_area`, `polygon_too_few_vertices`, …) **không tự sửa** —
  đếm vào `other_geometry_errors_untouched`, để user sửa tay.
- Endpoint `POST /api/projects/{pid}/repair-polygons`
  (routes_annotations.py): báo cáo before/after đầy đủ — `repaired_items`/
  `unrepairable_items` mang `annotation_id`, `old_polygon` →
  `new_polygon`, `strategy`, `reasons`, `status`; **không** đổi
  status/review flag/presence/transcription (kể cả rejected — polygon vẫn
  được sửa vì validation chạy trên mọi ann); ghi audit
  `provenance.polygon_repair = {at, reasons, strategy, old_polygon}`;
  idempotent; 404 nếu project không tồn tại.
- `dataset-summary` thêm `bad_polygon_count`; FE Dataset Builder: nút
  **"Repair bad polygons (N)"** (chỉ hiện khi N>0) + `window.confirm` +
  bảng before/after trong `<details>` + reload summary sau khi repair.
- Verify: `tests/test_polygon_repair.py` (5 test: bowtie+bounds+good
  untouched+flags bất biến+idempotent; unrepairable hoàn toàn ngoài biên;
  zero_area không đụng; rejected vẫn sửa polygon nhưng giữ status; 404).
  Suite **172 passed, 3 deselected**; FE build + vitest 14 OK. Live
  READ-ONLY workspace thật: drawing `bad_polygon_count=69`, demo `=2` —
  đúng 71 đã chẩn đoán. **Không** POST repair lên DB thật — user bấm nút
  sau khi restart server (`run.ps1`, 8080) + Ctrl+F5.
- Đo thêm cho bước review DET: 3/5 ảnh bị chặn **đã**
  `geometry_complete=1` (`14ef3db7` 66 rejected+4 reviewed, `f6c354a4`
  88+6, `04f1ac3c` 6 rejected+**698 reviewed**) → sau repair, eligible
  DET images 1→4 và REC export nhận lại ~698 anns của `04f1ac3c` (ảnh
  đang bị block khiến export v1 chỉ ra 590 crops). `f3aa617f` (418 anns
  proposed, 58 polygon hỏng) cần review tay mới vào DET; demo `0dbf0c9a`
  cần user confirm geometry-complete.
- Fixture notes: bowtie **đối xứng** có diện tích shoelace = 0 → bị bắt
  bởi `polygon_zero_area` **trước** self-intersection; test phải dùng
  bowtie bất xứng. `AnnotationIn.status` default = `reviewed` (không phải
  `proposed`) → assert "flags bất biến" bằng so sánh trước/sau, đừng
  hardcode trạng thái.

### D6-28 — REC fine-tune (Phase 06 B2): kiến trúc official, config phái sinh max_text_length 64 (2026-12-31)

- Plan cũ "CTC-only rec config" **bất khả thi** trên PaddleOCR v3.8.0 —
  bằng chứng từ source (repo pinned, không sửa):
  - `MultiLoss` (`rec_multi_loss.py`) chỉ nhận `CTCLoss`/`NRTRLoss`, tên khác
    → `NotImplementedError`; `tools/train.py` đọc `loss_config_list[1]`
    vô điều kiện trong nhánh MultiHead → IndexError nếu chỉ có 1 loss.
  - `MultiHead` assert `len(head_list) >= 2`; bỏ NRTRHead thì `gtc_head` kẹt
    `"sar"` → forward gọi `self.sar_head` không tồn tại.
  - `build_head = eval(name)(**config)`; CTCHead trần bỏ qua kwargs của Neck
    (không có `ctc_encoder`).
  → **Quyết định**: giữ nguyên kiến trúc + loss official (MultiHead
  [CTCHead + SVTR CTC-encoder + NRTRHead], MultiLoss [CTCLoss, NRTRLoss]).
- Config phái sinh `workspace/configs/PP-OCRv5_server_rec_finetune.yml`
  (tuyệt đối không đặt trong repo official): copy từ
  `PP-OCRv5_server_rec.yml` official, thay đổi **duy nhất**
  `Global.max_text_length` 25→64 (anchor lan sang NRTRHead.max_text_length).
  Lý do: `NRTRLabelEncode` bỏ sample `len >= max_text_length`,
  `BaseRecLabelEncode` bỏ `len > max_text_length`; rec v2 có label dài nhất
  47 ký tự → với 25 sẽ âm thầm mất 4 train/1 val/2 test; với 64 mất 0.
  Verify bằng diff YAML leaf: 104 leaves, đúng 2 diff (cùng max_text_length).
- Base model = **official training checkpoint** `PP-OCRv5_server_rec_pretrained.pdparams`
  (model_list.md dòng 189): 214,594,738 B,
  sha256 `8ce5dfc1294af6ee680d562841a9909257d6a9a9242387c2e8dc50ea8f647143`,
  545 key dynamic (`backbone.*`, `head.ctc_encoder.*`,
  `head.ctc_head.fc (120,18385)`, `head.before_gtc.*`, `head.gtc_head.*`,
  `head.tgt_word_prj (384,18389)`) → backbone/neck/decoder load; CTC fc +
  NRTR vocab re-init cho dict VN (đúng kỳ vọng). `inference.pdiparams`
  paddlex local (84,390,117 B, flattened naming) **không** dùng làm base
  training được.
- Dict v2 (18398 dòng) = `ppocrv5_dict.txt` official (18383) + 15 entry
  (space + 14 chữ VN hoa); `use_space_char: true` thêm space lần nữa →
  duplicate vô hại → fc = 18400 class. `Global.character_dict_path` do
  orchestrator inject từ dataset version lúc chạy (SYSTEM key, không sửa
  tay từ UI).
- Núm VRAM của rec = `Train.sampler.first_bs` (whitelist mới 1–128,
  `tasks:["rec"]` trong UI schema): khi có `Train.sampler`,
  `build_dataloader` **bỏ qua** `Train.loader.batch_size_per_card`;
  MultiScaleSampler tính batch = 320·32·first_bs/(h·w) mỗi scale
  ([[320,32],[320,48],[320,64]]). Key rec-only
  (`Global.character_dict_path`, `Global.max_text_length`,
  `Train.sampler.first_bs`) bị từ chối trên run det.
- rec smoke run bị **chặn** (create + preflight route): dữ liệu tổng hợp là
  det-only. rec export = MVP: `export_model.py` + artifact check;
  `inference_verification: skipped` (đọc hiểu chữ verify bằng 06E/
  `tools/infer_rec.py`); `fixture_image_ids` trên rec → 400. Model inference
  rec export ra = **đồ thị CTC-only** (MultiHead.forward trả `ctc_out` ở eval
  mode) + PostProcess CTCLabelDecode.
- logparser: det yml official đặt `cal_metric_during_train: false` → run det
  không bao giờ in dòng eval (giải thích train.log det không có metric);
  rec yml `true` + `calc_epoch_interval: 1` → mỗi epoch có
  `cur metric, acc: …, norm_edit_dis: …` và `best metric, …, best_epoch: N`.
  Parser: regex cố định của det chạy **trước** (shape lịch sử giữ nguyên),
  sau đó parser generic `key: value` (bool/int/float) cho rec.
- Migration **v6**: `training_runs.task` VARCHAR(16) DEFAULT 'det' (row cũ =
  det); cột `TrainingRun.task` + `run_summary`/manifest/export report đều
  mang task; `refs_for_task` lọc base-model theo task.
- Verify: `tests/test_training_rec_b2.py` (13 test: config_gen rec + task
  check + rec-only rejection + bounds first_bs; logparser dòng rec + regression
  det; create_run gates + default task; export rec artifacts-only + TEST_ONLY
  + regression det fixtures; API presets + preflight 400). Suite
  **185 passed, 3 deselected**; tsc + vitest 14 + build OK (bundle
  `index-DZJ-MJw8.js`). Sanity backend: import ok, rec base load
  (max_text_length 64), det từ chối first_bs, `verify_all` 2 base ok sha khớp.
- Plan run rec thật đầu tiên (sau khi user restart 8080): dataset v2
  `0511b7a3be0243af98aef1674eb621f9`, overrides: epoch_num 30,
  save_epoch_step 5, `Train.sampler.first_bs` 16 (batch 16/10/8 mỗi scale),
  `Train.loader.num_workers` 4, eval official [0,2000]. Val = 4 crops → acc
  nhiễu, báo cáo trung thực.

### D6-29 — "Train cả hai" (task="both"): cặp det+rec một cú tạo (2026-12-31)

- User yêu cầu sau B2: một chức năng train **cả hai** model từ cùng một
  dataset version. Thiết kế: **2 run riêng lẻ, chạy tuần tự** — KHÔNG phải
  multi-task trong 1 process (PaddleOCR không có official config det+rec
  training chung; giữ ràng buộc "official implementation").
- `POST /api/training/runs` với `task="both"` (chỉ `kind="real"`):
  - det run nhận overrides **minus** `REC_ONLY_OVERRIDES`; rec run nhận
    toàn bộ; chung dataset_id/version + authorization.
  - **Auto-start cả hai** (tiền lệ: route smoke đã create+start): queue của
    orchestrator tuần tự nghiêm ngặt (`_loop` → `_execute` block đến
    `proc.wait()`) → det train trước, rec tự chạy sau; GPU lock không bao giờ
    tranh chấp giữa 2 run của chính nó (lock chỉ chặn process ngoài/run cũ).
  - Response shape khác: single task → summary; both →
    `{"runs": [det, rec], "started": true}`. FE store bắt `runs` array,
    select run đầu (det).
  - Từ chối: `kind="smoke"` + both (400 "requires kind='real'"),
    `resumed_from` + both (400, resume là per-run).
- `POST /api/training/preflight` với `task="both"`: preflight 2 pseudo-run
  (det + rec) rồi merge — tên check prefix `det:`/`rec:`, `ok` = cả hai pass;
  rec check labels rec + `character_dictionary.txt`, det check labels det.
- **Orchestrator/config_gen/db không đổi** — tính năng thuầnroute+FE:
  `create_run`/`start_run`/`preflight` vốn đã task-aware từ B2.
- FE: radio thứ ba "cả hai — det + rec (2 runs, chạy tuần tự)" (disabled khi
  smoke); chọn both → hiện **tất cả** knobs (gồm `first_bs`); note sampler áp
  dụng khi task ≠ det; cột Task trong bảng runs + chip per-run hiển thị task
  riêng của từng run.
- Verify: 5 test mới trong `tests/test_training_rec_b2.py` (tạo pair + split
  overrides + auto-start queued; từ chối smoke/resume; preflight merge prefix
  + ok=False khi dataset không tồn tại; preflight smoke 400). Suite
  **190 passed, 3 deselected**; FE tsc + vitest 14 + build OK (bundle
  `index-C2sj97oj.js`).
- Ghi chú: nếu rec create fail sau khi det đã tạo (validation lỗi), det run
  còn ở trạng thái `created` — chấp nhận được (hiện trongruns list, không tự
  start).

### D6-30 — Xóa kết quả Auto-OCR theo ảnh: bảo vệ công sức review trước (2026-12-31)

- **API mới** `DELETE /api/images/{image_id}/ocr-annotations?include_reviewed=&dry_run=`
  (routes_ocr.py): chỉ hàng `source='ocr'` là ứng viên xóa; annotation vẽ tay
  (`source='human'`) không bao giờ bị đụng.
- **Protect predicate** `_ocr_ann_touched`: `status` ∈ {reviewed, rejected,
  ignored}, hoặc `geometry_status` ∈ {reviewed, rejected, ignored}, hoặc
  `transcription_status` ∈ {reviewed, unreadable}, hoặc `text_presence` ≠
  unknown, hoặc `transcription` có nội dung → giữ lại, trừ khi
  `include_reviewed=true` (user tick checkbox confirm).
- **409** nếu ảnh còn OcrJob active (PENDING_JOB_STATES) — cancel job trước;
  **404** ảnh không tồn tại. Response: `{dry_run, deleted, will_delete,
  kept_ocr_reviewed, kept_human, by_detector}` — `by_detector` đếm theo
  `provenance.detector` của các box sẽ xóa. Xong thì `refresh_image_status`
  cập nhật `annotation_status` của ảnh.
- **Pitfall SQLAlchemy**: `Image.annotations` là `lazy="selectin"` trong khi
  session dùng `expire_on_commit=False` → collection bị cache lúc `db.get` và
  KHÔNG refresh sau commit; phải `db.refresh(image)` trước
  `refresh_image_status`, nếu không status tính từ collection cũ (test bắt
  được lỗi này). Áp dụng cả route lẫn helper seed trong test.
- **FE**: section "Auto-OCR results on this image" trong AutoAnnotatePanel
  (giữa Detection model và Resolution policy): số liệu dry-run fetch bằng
  useEffect (deps `image?.id`, `finished?.id/status`, `clearResult`,
  `includeReviewed` — tránh phụ thuộc object identity gây re-fetch mỗi giây);
  checkbox "Include reviewed / rejected rows"; nút `btn danger` "Clear
  Auto-OCR results" (disabled khi job đang chạy / busy / `will_delete=0`) +
  `window.confirm`. Store: `clearOcrResults` (flush local drafts trước →
  DELETE → reload annotations nếu cùng ảnh → `loadSummary`). Types:
  `OcrClearResult`; api: `clearOcrAnnotations(imageId, {includeReviewed, dryRun})`.
- **Use case**: sau khi train det export, user muốn chạy lại OCR bằng model
  fine-tune khác — xóa các proposals chưa review của model cũ mà không mất
  annotation đã review/vẽ tay.
- **Tests**: 6 test mới trong tests/test_ocr_api.py (protection mặc định,
  include_reviewed, presence/unreadable được bảo vệ, 404, 409 active job,
  refresh annotation_status). Suite **197 passed, 3 deselected**; FE tsc +
  vitest 14/14 + build OK (bundle `index-D-0fTeyF.js`).

## Ràng buộc kế thừa (từ các phase trước, vẫn hiệu lực)

- Pinned clone `finetune_OCR/PaddleOCR` v3.8.0 @ 5cf92330 — không pull/upgrade.
- Không cài/nâng cấp paddle, CUDA, cuDNN; deps mới chỉ khi user duyệt
  (6 gói `--no-deps` đã duyệt cho Phase 03/04).
- Không upload ảnh vẽ công ty ra dịch vụ ngoài; mọi xử lý local.
- Official training checkpoints làm nguồn weights; không fabricate metrics.
- Ảnh gốc byte-identical; production pipeline không bị chạm.
- User tự chạy server qua `scripts/run.ps1` (localhost 127.0.0.1:8080).