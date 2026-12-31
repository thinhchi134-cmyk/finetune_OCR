# Drawing OCR Training Studio
## Studio Phase 06 — Detection Evaluation and Model Comparison

## 1. Objective

Extend the existing Drawing OCR Training Studio with a reproducible detection evaluation, model comparison, performance benchmarking and error analysis system.

The objective is to determine whether a fine-tuned PP-OCRv5_server_det model performs better than the original pretrained detector on human-annotated engineering drawings.

Phase 06 is an evaluation phase, not a training phase.

Use the official PaddleOCR detection evaluator as the primary accuracy measurement implementation.

Support multiple compatible detector versions.

Do not introduce new OCR architectures or modify model weights.

## 2. Persistent specification and project documentation

Before implementation:

1. Save this complete specification verbatim into `docs/specs/PHASE_06.md`.
2. Read `docs/specs/PHASE_05.md`.
3. Read `docs/IMPLEMENTATION_STATUS.md`.
4. Read `docs/DECISIONS.md`.
5. Inspect the actual repository and available artifacts.

Treat the specification file as the authoritative implementation contract.

Do not replace the original specification with a reconstructed summary.

Update implementation status after each completed subphase.

After context compaction or session restart, read these documents before continuing.

Preserve the original roadmap:

- Phase 06: Detection Evaluation.
- Phase 07: Recognition Evaluation and Fine-tuning, including dictionary strategy, if necessary.
- Phase 08: Model Registry and Integration.

Do not silently reorder these phases.

## 3. Current implementation status

According to the latest implementation report:

- Phase 01–04: Complete.
- Phase 05A: Complete.
- Phase 05B: Real GPU synthetic smoke test passed.
- Phase 05C: Software-complete and smoke-complete.
- Phase 05D: Software-complete and smoke-complete.
- Backend tests: 83 passed, 2 slow tests deselected.
- Frontend tests: 14 passed.
- Official PaddleOCR: v3.8.0, commit 5cf92330.
- PaddlePaddle: 3.2.2.
- GPU: RTX A1000, 8 GB.
- Official pretrained checkpoint: SHA256 verified.
- Real engineering fine-tuning: pending human-reviewed data.

Verify these claims against actual repository artifacts where available.

Do not assume that a real fine-tuned engineering model already exists.

Synthetic checkpoints are TEST-ONLY artifacts.

## 4. Implementation subphases

Implement Phase 06 in five sequential subphases:

- 06A: Evaluation contracts, model compatibility and official evaluator integration.
- 06B: Controlled inference and accuracy benchmarking.
- 06C: Error analysis, resolution analysis and visual evidence.
- 06D: Evaluation API, persistence and frontend.
- 06E: End-to-end verification and hard-case export.

Preserve completed Phase 01–05 functionality.

## 5. Input specification

Required inputs:

- Immutable dataset ID and version.
- Dataset manifest and checksums.
- Selected evaluation partition.
- Original source images or explicitly reviewed complete evaluation regions.
- Human-reviewed text polygons.
- Ignore-region annotations.
- One or more compatible detector models.
- Model provenance.
- Model inference configuration.
- Selected evaluation device.

Configurable inputs:

- Evaluation run name.
- Selected models.
- Evaluation mode.
- Detection input resolution.
- Detection resize policy.
- Detection threshold.
- Box threshold.
- Unclip ratio.
- Polygon output type.
- Warm-up count.
- Performance repetition count.
- Error analysis thresholds.
- Text-size bins.
- Drawing category filters.
- Random seed where applicable.

Only expose parameters supported by the actual selected inference implementation.

Do not expose non-functional controls.

## 6. Output specification

Create isolated, reproducible evaluation runs under:

```text
workspace/
    evaluation_runs/
        <evaluation_run_id>/
            run_manifest.json
            environment_report.json
            dataset_reference.json
            model_references.json
            evaluation_config.json
            evaluation.log
            comparison.json
            comparison.csv
            models/
                <model_id>/
                    predictions.jsonl
                    official_metrics.json
                    per_image_metrics.json
                    matches.jsonl
                    error_registry.json
                    performance.json
                    stratified_metrics.json
                    overlays/
                    contact_sheets/
            resolution_benchmark/
                results.json
                results.csv
            reports/
                evaluation_summary.json
                error_summary.json
                integrity_report.json
                limitations.json
            review_queue/
                hard_cases.json
                review_manifest.json
                previews/
```

Generate optional directories only when the corresponding evaluation feature is enabled.

All reported metrics must be traceable to actual predictions, ground truth and evaluator settings.

Do not fabricate results.

## 7. Model compatibility and provenance

Support:

- Original pretrained PP-OCRv5_server_det inference model.
- Compatible inference models exported by Phase 05.
- Multiple fine-tuned detector versions.
- TEST-ONLY models for isolated software verification.

For each model, record:

- Model ID.
- Architecture.
- Model type.
- Source checkpoint.
- Training run ID when available.
- Training dataset version.
- Inference artifact paths.
- File hashes.
- Inference configuration.
- Runtime compatibility.
- TEST-ONLY status.

Verify that the model can be loaded and used for actual inference.

Do not assume compatibility based on filenames alone.

Do not implement a full production model registry in this phase.

Reuse existing Phase 05 artifact records.

Synthetic models must not be selectable as production candidates.

## 8. Evaluation dataset eligibility

Accept only validated immutable dataset versions.

Verify:

- Dataset integrity.
- Image checksums.
- Ground-truth polygon validity.
- Evaluation partition availability.
- Image-level geometry completeness.
- Ignore-region consistency.
- Source drawing split isolation.
- Source project isolation where applicable.
- Model training dataset provenance.

Do not use partially annotated full drawings for standard detection accuracy evaluation.

Missing ground truth must not be interpreted as confirmed background.

For model comparisons, use the exact same eligible evaluation images and ground truth.

If a model has previously trained on an evaluation image, report contamination and exclude it from valid held-out evaluation.

If training provenance is unavailable, report that held-out independence cannot be established.

Do not claim generalization when evaluation data independence is unknown.

## 9. Validation and test partition policy

Support two evaluation purposes.

### Development evaluation

Use the validation partition for:

- Model comparison.
- Checkpoint selection.
- Resolution selection.
- Threshold tuning.
- Error analysis.
- Hyperparameter decisions.

### Final held-out evaluation

Use the test partition only after:

- Model weights are selected.
- Inference settings are frozen.
- Evaluation configuration is finalized.
- The user explicitly authorizes final evaluation.

Record test partition access.

Do not repeatedly tune inference settings using test results.

Do not run resolution sweeps or threshold optimization on the held-out test partition.

If test errors are later used to improve the model, the affected test data must no longer be treated as untouched held-out data.

Require a new independent test set for subsequent unbiased evaluation.

## 10. Evaluation modes

Implement two distinct comparison modes.

### Mode A — Controlled model comparison

Use identical:

- Evaluation images.
- Ground truth.
- Inference runtime where compatible.
- Resize policy.
- Input resolution.
- Post-processing settings.
- Matching policy.
- Device.

This mode measures the effect of changing model weights under comparable inference conditions.

If identical settings are incompatible with one model, report the incompatibility.

Do not silently change settings.

### Mode B — Deployment configuration comparison

Allow each model to use its own explicitly selected inference configuration.

Record every configuration difference.

This mode compares complete inference configurations, not isolated model-weight improvements.

Never mix results from these modes without clear labeling.

Default to Mode A for pretrained versus fine-tuned PP-OCRv5 comparisons.

## 11. Phase 06A — Official evaluator integration

Inspect the official detection evaluator in the pinned PaddleOCR repository.

Verify:

- Polygon representation.
- Polygon intersection calculation.
- IoU threshold.
- Matching algorithm.
- Ignore-region behavior.
- Invalid polygon handling.
- Dataset-level aggregation.
- Empty-ground-truth handling.
- Empty-prediction handling.

Reuse the official implementation for primary detection metrics.

Do not replace the official matching algorithm with a custom greedy or Hungarian matching algorithm.

If the official evaluator does not expose match details, implement a diagnostic adapter that reproduces its matching decisions.

Verify diagnostic counts against official evaluator outputs.

Any alternative matching method must be reported separately as diagnostic analysis.

Do not mix alternative matching results with official metrics.

## 12. Phase 06B — Controlled inference algorithm

For every selected model:

1. Verify model artifact integrity.
2. Initialize the compatible inference runtime.
3. Load the frozen evaluation configuration.
4. Perform configured warm-up inference.
5. Iterate through the selected evaluation images.
6. Load each original-resolution image.
7. Apply the selected inference preprocessing.
8. Execute detector inference.
9. Apply verified detector post-processing.
10. Restore predicted polygons to original-image coordinates.
11. Validate predicted polygons.
12. Persist raw prediction records.
13. Match predictions against ground truth using the official evaluator.
14. Calculate accuracy metrics.
15. Record performance metrics.
16. Generate diagnostic artifacts.

Use the same original-image coordinate system for predictions and ground truth.

Do not compare resized-image coordinates against original-image coordinates.

Do not modify original images.

Run models sequentially by default to avoid GPU memory interference.

Do not import PaddlePaddle into the FastAPI backend process.

Reuse the verified subprocess isolation strategy from Phase 05.

## 13. Prediction schema

Persist every evaluated image and its predictions.

Example schema:

```json
{
  "image_id": "drawing-001",
  "model_id": "ppocrv5-base",
  "image_width": 4123,
  "image_height": 1998,
  "coordinate_space": "original_image",
  "status": "completed",
  "predictions": [
    {
      "prediction_id": "pred-000001",
      "polygon": [[100, 200], [160, 200], [160, 225], [100, 225]],
      "detection_score": null
    }
  ],
  "timing_ms": {
    "preprocessing": null,
    "inference": null,
    "postprocessing": null,
    "total": null
  }
}
```

The example is a schema illustration, not actual inference output.

Use null for unavailable detector scores or timing components.

Do not invent confidence scores.

Record failed images explicitly.

Do not silently omit inference failures.

A comparison with failed images must be marked incomplete unless an explicitly documented common-subset diagnostic evaluation is performed.

## 14. Accuracy metrics

Calculate official detection metrics:

```text
Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

Hmean = 2 * Precision * Recall / (Precision + Recall)
```

Follow the official evaluator's handling of zero denominators and ignored regions.

Report:

- Evaluated image count.
- Eligible ground-truth count.
- Ignored ground-truth count.
- Prediction count.
- Ignored prediction count.
- True positives.
- False positives.
- False negatives.
- Precision.
- Recall.
- Hmean.
- Matching threshold.
- Evaluator implementation reference.

Calculate dataset-level metrics using the official aggregation method.

Do not use an unweighted average of per-image Hmean as a replacement for official dataset Hmean.

Per-image macro averages may be reported separately.

Do not report object detection mAP unless a separate valid implementation and suitable confidence scores are available.

## 15. Model comparison

Compare every candidate against the selected baseline model.

Report:

- Precision difference.
- Recall difference.
- Hmean difference.
- False-positive difference.
- False-negative difference.
- Latency difference.
- Peak GPU memory difference.
- Evaluated image count.
- Configuration differences.

Distinguish percentage-point changes from relative percentage changes.

For each ground-truth text instance, classify paired model outcomes:

- Detected by both models.
- Recovered by the candidate model.
- Regressed in the candidate model.
- Missed by both models.

For unmatched predictions, compare spatially corresponding false positives where appropriate.

Do not assume that two models assign identical prediction IDs.

Use ground-truth IDs and verified spatial correspondence.

If enough independent drawings are available, optionally calculate drawing-level paired bootstrap confidence intervals.

Report sample-size limitations.

Do not claim statistically reliable improvement from a tiny evaluation dataset.

## 16. Phase 06C — Error analysis algorithm

Preserve the official TP, FP and FN assignments.

Perform additional geometry diagnostics separately.

### Error categories

Support:

- True positive.
- False positive.
- False negative.
- Partial detection.
- Localization error.
- Duplicate detection.
- Split detection.
- Merged detection.
- Invalid prediction.
- Ignored region.
- Inference failure.
- Uncertain diagnostic category.

### Geometry evidence

For relevant prediction and ground-truth pairs, calculate:

- Polygon IoU.
- Intersection area.
- Intersection over ground-truth area.
- Intersection over prediction area.
- Centroid distance.
- Relative polygon dimensions.
- Orientation difference where meaningful.

Use a spatial index or bounding-box prefilter to avoid unnecessary all-pairs polygon calculations.

Perform exact polygon geometry calculations for candidate pairs.

### Partial detection

Identify predictions that overlap a ground-truth region but cover only part of it or fail the official matching criterion.

### Split detection

Identify cases where multiple predictions collectively overlap one ground-truth text instance.

### Merged detection

Identify cases where one prediction overlaps multiple distinct ground-truth text instances.

### Duplicate detection

Identify unmatched predictions that substantially overlap an already matched ground-truth instance.

Diagnostic thresholds must be configurable and recorded.

Diagnostic categories may overlap.

Do not force every error into exactly one category when evidence is ambiguous.

Do not alter official metric counts based on diagnostic categories.

## 17. Engineering-specific false-positive analysis

Provide a manual error review taxonomy for engineering drawings.

Suggested categories:

- Circular structural symbol.
- Rectangular structural symbol.
- Pile symbol.
- Grid intersection.
- Dimension line.
- Arrowhead.
- Hatch pattern.
- Structural wall or column.
- Table border.
- Drawing frame.
- Leader line.
- Other geometric symbol.
- Unknown.

These categories are review labels, not automatic semantic ground truth.

Do not introduce a new object detection model to classify false positives.

Do not infer structural component types from geometry alone.

Allow the user to assign or correct error categories manually.

Preserve review history.

## 18. Stratified evaluation

Report detector performance by available metadata:

- Drawing category.
- Source project.
- Image resolution.
- Text size.
- Text orientation.
- Scan quality.
- Text density.
- Drawing complexity where explicitly annotated.

### Text-size analysis

Estimate original text-region height using a documented oriented polygon geometry method.

Suggested configurable bins:

- Below 8 pixels.
- 8 to below 16 pixels.
- 16 to below 32 pixels.
- 32 to below 64 pixels.
- 64 pixels and above.

These are diagnostic bins, not universal OCR readability thresholds.

Record the estimated effective text size after inference preprocessing.

Report ground-truth count, matched count, missed count and recall for each bin.

Do not assign false positives to ground-truth size bins without a valid association policy.

### Orientation analysis

Use human-confirmed orientation metadata where available.

Otherwise, report estimated geometric orientation separately.

Do not assume geometric orientation establishes reading direction.

### Drawing category analysis

Report precision, recall and Hmean for groups with valid complete ground truth.

Unknown metadata must remain unknown.

Do not fabricate drawing categories.

Always display the sample count associated with each metric.

## 19. Resolution benchmark

Implement an optional resolution sweep on the validation partition.

Suggested candidate settings:

- 960.
- 1536.
- 1920.
- 2560.
- 3000.
- Native resolution where supported.

Verify the actual meaning of the selected detector resize parameters.

Record actual input tensor dimensions and effective resize scale.

For each supported resolution, measure:

- Precision.
- Recall.
- Hmean.
- Small-text recall.
- False-positive count.
- False-negative count.
- Inference latency.
- End-to-end latency.
- Peak GPU memory.
- Failed image count.

Evaluate one model and resolution configuration at a time.

Do not merge detections from multiple resolutions.

Do not implement multi-scale recovery in this phase.

The objective is to compare independent inference configurations, not maximize detection count.

Skip unsupported or unsafe resolutions with explicit reasons.

Do not silently reduce the requested resolution after an out-of-memory error.

## 20. Performance benchmarking

Measure actual runtime performance.

Record:

- Model initialization time.
- Image decoding time.
- Preprocessing time where accessible.
- Model inference time where accessible.
- Post-processing time where accessible.
- End-to-end time.
- Images per second.
- Mean latency.
- Median latency.
- P90 latency.
- P95 latency.
- Maximum latency.
- GPU memory baseline.
- Peak GPU memory.
- GPU model.
- Runtime versions.

Use configurable warm-up iterations.

Exclude warm-up samples from steady-state latency statistics.

Synchronize GPU execution appropriately when measuring GPU inference time.

Do not report asynchronous dispatch time as completed inference latency.

Distinguish process-level GPU memory from device-wide memory measurements.

Record the GPU memory sampling method and interval.

If fine-grained timing is unavailable, report only verified end-to-end timing.

Do not fabricate timing breakdowns.

Use the same measurement policy across compared models.

## 21. Visual evaluation artifacts

Generate overlays using original-resolution images.

Required overlay categories:

- Ground truth.
- Raw predictions.
- True positives.
- False positives.
- False negatives.
- Ignored regions.
- Geometry diagnostic errors.

Suggested colors:

- Green: true positives.
- Red: false positives.
- Orange: false negatives.
- Purple: split, merge or localization diagnostics.
- Gray: ignored regions.

Provide a visible legend.

Use distinct line styles when categories overlap.

Generate:

```text
01_ground_truth.png
02_predictions.png
03_evaluation_overlay.png
04_false_positives.png
05_false_negatives.png
06_geometry_errors.png
```

Generate model-specific overlays.

Support side-by-side comparison using the same original image.

Do not permanently draw overlays onto source images.

## 22. Error contact sheets

Generate contact sheets for:

- False positives.
- False negatives.
- Partial detections.
- Duplicate detections.
- Split detections.
- Merged detections.
- Candidate model regressions.
- Candidate model recoveries.

Each sample must include:

- Original-resolution crop or context crop.
- Source image ID.
- Ground-truth ID when applicable.
- Prediction ID when applicable.
- Error category.
- Model ID.
- Relevant overlap statistics.
- Original-image coordinates.

Use configurable context padding.

Do not crop away the surrounding geometry needed to understand engineering false positives.

Generate paginated contact sheets for large error sets.

## 23. Hard-case review queue

Export a review queue from development evaluation errors.

Prioritize:

- Text missed by multiple models.
- New regressions introduced by fine-tuning.
- Small text failures.
- Repeated geometric false positives.
- Split and merge errors.
- Ambiguous ground-truth regions requiring human inspection.

Preserve source image and annotation provenance.

Allow the user to open the corresponding original image in the existing annotation workspace.

Do not automatically modify existing reviewed annotations.

Do not automatically convert predictions into verified training labels.

Do not automatically add evaluation data to the training partition.

For held-out test errors, restrict training reuse and clearly warn about test-set contamination.

A hard-case queue is a human review tool, not an automatic dataset mutation mechanism.

## 24. Phase 06D — Evaluation persistence

Persist evaluation runs in the existing application database.

Suggested states:

- created
- preflight
- blocked
- queued
- initializing
- warming_up
- evaluating
- matching
- analyzing
- generating_artifacts
- verifying
- cancelling
- cancelled
- completed
- failed

Persist:

- Evaluation run ID.
- Dataset ID and version.
- Selected partition.
- Model references.
- Evaluation mode.
- Configuration hash.
- Process metadata.
- Start and end timestamps.
- Current model.
- Processed image count.
- Total image count.
- Current stage.
- Error information.
- Artifact paths.

Prevent accidental overwrite of completed evaluation runs.

Persist raw predictions so that diagnostic analysis can be repeated without rerunning inference when compatible.

Do not change previously recorded official metrics silently.

## 25. Evaluation process orchestration

Run evaluation in an isolated subprocess.

Reuse existing GPU resource locking.

Prevent simultaneous GPU-heavy:

- Training jobs.
- Evaluation jobs.
- Automatic OCR annotation jobs.

Support:

- Start.
- Progress monitoring.
- Log streaming.
- Cancellation.
- Failure recovery.
- Application restart reconciliation.

Run evaluation outside the main HTTP request process.

Do not expose arbitrary subprocess arguments through the browser.

Do not report cancelled or failed runs as completed.

Do not modify model weights.

## 26. Evaluation frontend

Add an Evaluation page to the existing Studio.

Suggested route:

```text
/evaluation
```

### Configuration panel

Support:

- Immutable dataset selection.
- Validation or test partition selection.
- Multiple model selection.
- Baseline model selection.
- Evaluation mode.
- Inference resolution.
- Supported post-processing parameters.
- Performance measurement settings.
- Optional resolution benchmark.
- Preflight.
- Start evaluation.
- Cancel evaluation.

Require explicit confirmation for final held-out test evaluation.

### Results dashboard

Display:

- Model comparison table.
- Precision, recall and Hmean.
- TP, FP and FN.
- Evaluated sample counts.
- Latency statistics.
- Peak GPU memory.
- Metric differences from baseline.
- Evaluation configuration differences.
- Dataset provenance.
- Model provenance.
- Evaluation warnings.

### Visual comparison

Support:

- Drawing selection.
- Synchronized zoom and pan.
- Side-by-side model overlays.
- Ground-truth visibility toggle.
- Prediction visibility toggle.
- TP, FP and FN filters.
- Geometry diagnostic filters.
- Original-image coordinates.

Reuse the existing Konva coordinate utilities where practical.

### Error explorer

Support:

- Filtering by model.
- Filtering by drawing.
- Filtering by error type.
- Filtering by text size.
- Filtering by orientation.
- Filtering by drawing category.
- Opening error context crops.
- Manual false-positive categorization.
- Opening the annotation workspace.
- Exporting the hard-case review queue.

### Evaluation history

Support:

- Reopening completed runs.
- Inspecting failed runs.
- Downloading reports.
- Opening artifact folders.
- Comparing compatible previous runs.

Do not present illustrative metrics as actual results.

## 27. API specification

Follow existing FastAPI conventions.

Suggested endpoints:

```text
GET  /api/evaluation/capabilities
GET  /api/evaluation/models
GET  /api/evaluation/datasets

POST /api/evaluation/preflight
POST /api/evaluation/runs

GET  /api/evaluation/runs
GET  /api/evaluation/runs/{run_id}
POST /api/evaluation/runs/{run_id}/start
POST /api/evaluation/runs/{run_id}/cancel

GET  /api/evaluation/runs/{run_id}/metrics
GET  /api/evaluation/runs/{run_id}/comparison
GET  /api/evaluation/runs/{run_id}/logs
GET  /api/evaluation/runs/{run_id}/images
GET  /api/evaluation/runs/{run_id}/errors
GET  /api/evaluation/runs/{run_id}/artifacts

POST /api/evaluation/runs/{run_id}/errors/{error_id}/review
POST /api/evaluation/runs/{run_id}/export-hard-cases
```

Adapt endpoint names to existing repository conventions.

Validate dataset IDs, model IDs, run IDs and filesystem paths.

Prevent path traversal.

Do not expose unrestricted filesystem access.

## 28. Outstanding Phase 05 verification

Before authorizing real engineering fine-tuning, address the following verification gaps from the Phase 05 implementation report.

### Training transform inspection

Provide at least a lightweight CLI diagnostic that uses the actual official training transforms.

Export:

- Original training sample.
- Transformed sample.
- Transformed polygons where accessible.
- Supervision maps.
- Effective text dimensions.
- Ignored and clipped region statistics.

Do not implement an unnecessarily complex new frontend for this diagnostic.

The objective is to verify that small engineering text remains adequately represented during training.

### Stop and resume verification

Run an isolated synthetic training lifecycle test.

Verify:

- Safe interruption.
- Valid checkpoint availability.
- Actual checkpoint reload.
- Optimizer state restoration where supported.
- Scheduler state restoration where supported.
- Epoch or step continuation.

Distinguish weights-only initialization from full training resume.

### Slow regression tests

Inspect the two previously deselected slow tests.

Run them when the required environment is available.

Report actual results and blockers.

Do not claim that deselected tests passed.

These verification tasks must not trigger unauthorized real training.

## 29. Testing requirements

Preserve existing Phase 01–05 tests.

Add focused tests for:

- Dataset eligibility.
- Evaluation partition isolation.
- Model provenance validation.
- Model training-data contamination detection.
- Official evaluator integration.
- Perfect-match predictions.
- False positives.
- False negatives.
- Duplicate predictions.
- Ignored regions.
- Empty predictions.
- Empty ground truth.
- Invalid polygons.
- Original-image coordinate consistency.
- Split detection diagnostics.
- Merged detection diagnostics.
- Partial detection diagnostics.
- Dataset-level metric aggregation.
- Stratified metric calculation.
- Paired model comparison.
- Resolution configuration validation.
- Inference failure handling.
- Evaluation process lifecycle.
- GPU resource locking.
- Evaluation cancellation.
- Metrics persistence.
- Artifact integrity.
- Hard-case provenance.
- Test partition protection.
- Original image integrity.
- Path traversal prevention.

Use deterministic synthetic geometry fixtures with known expected results to verify evaluator correctness.

Synthetic test fixtures must remain isolated from real datasets.

Mocked inference may be used for software unit tests.

Mocked inference must never be presented as actual model evaluation evidence.

## 30. Phase 06E — End-to-end verification

Run actual end-to-end evaluation through the Studio interface.

Use:

- The verified pretrained detector.
- A compatible TEST-ONLY inference model from Phase 05.
- Isolated synthetic evaluation fixtures with known ground truth.

Verify:

1. Model selection.
2. Dataset selection.
3. Evaluation preflight.
4. Actual GPU inference.
5. Prediction persistence.
6. Official metric calculation.
7. Model comparison.
8. Error classification.
9. Visual overlay generation.
10. Contact sheet generation.
11. Hard-case review export.
12. Evaluation history persistence.
13. Cancellation and failure handling.

Where available, run actual inference on:

- drawing_002.png.
- pile_layout.png.

If complete human-reviewed ground truth is unavailable for these drawings, label these runs as visual or performance diagnostics only.

Do not report accuracy metrics for unannotated engineering drawings.

Do not claim synthetic model performance represents real engineering OCR quality.

## 31. Acceptance criteria

Phase 06 software implementation is complete when the user can:

1. Open the Evaluation page.
2. Select a validated immutable evaluation dataset.
3. Select multiple compatible detector models.
4. Choose a baseline model.
5. Run evaluation preflight.
6. Execute actual inference.
7. Obtain official precision, recall and Hmean.
8. Inspect TP, FP and FN counts.
9. Compare model performance.
10. Inspect original-resolution overlays.
11. Explore individual detection errors.
12. Inspect small-text performance.
13. Run a validation-only resolution benchmark.
14. Inspect latency and GPU memory measurements.
15. Export a hard-case review queue.
16. Reopen completed evaluation runs.
17. Verify dataset and model integrity.
18. Verify that no model weights or original images were modified.
19. Verify that synthetic models remain TEST-ONLY.
20. Verify that the held-out test partition is protected from development tuning.

Clearly distinguish:

- Evaluation software complete.
- Synthetic evaluation verification complete.
- Real engineering evaluation pending.
- Real engineering evaluation complete.

Do not claim the final two states are complete without actual supporting evidence.

## 32. Scope restrictions

Do not implement:

- Recognition fine-tuning.
- Character dictionary replacement.
- Tesseract training.
- New OCR architectures.
- New object detection architectures.
- Multi-scale detection recovery.
- Automatic ground-truth correction.
- Automatic hard-case training.
- Automatic production deployment.
- Full production model registry.
- Structural component recognition.
- Symbol matching.
- Text-to-object semantic association.

Do not introduce unnecessary dependencies.

Do not reinstall existing PaddlePaddle, CUDA or cuDNN environments without approval.

Do not upload company drawings, datasets or model artifacts to external services.

Prioritize reliable evaluation and actual visual evidence.

## 33. Final implementation report

Provide:

- Changed files.
- Database migrations.
- Official evaluator implementation reference.
- Evaluation matching policy.
- Dataset compatibility report.
- Model compatibility report.
- Actual prediction artifacts.
- Official evaluator verification results.
- Actual synthetic evaluation metrics.
- Accuracy comparison reports.
- Performance benchmark reports.
- Resolution benchmark results where executed.
- Error overlays.
- Contact sheets.
- Hard-case export evidence.
- UI screenshots.
- Backend test results.
- Frontend test results.
- Slow-test status.
- Training-transform diagnostic status.
- Stop and resume verification status.
- Exact launch commands.
- Known limitations.
- Remaining blockers for real engineering evaluation.

Update:

- `docs/specs/PHASE_06.md`
- `docs/IMPLEMENTATION_STATUS.md`
- `docs/DECISIONS.md`

Preserve the original specification verbatim.

Stop after Phase 06.

Wait for user acceptance and valid human-reviewed engineering data before proceeding to Phase 07.

Do not automatically begin recognition fine-tuning.