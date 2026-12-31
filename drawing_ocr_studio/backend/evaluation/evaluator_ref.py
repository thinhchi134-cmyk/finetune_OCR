"""Phase 06A — reference block for the official DET evaluator (spec §11).

The primary detection metrics of every evaluation run are produced by the
official PaddleOCR evaluator inside the evaluation worker:

    ppocr/metrics/eval_det_iou.py  class DetectionIoUEvaluator  (v3.8.0 @ 5cf92330)
      - polygon representation: sequences of [x, y] pairs (shapely Polygon)
      - intersection: shapely Polygon(...).intersection(...).area   (:19-26)
      - IoU threshold: iou_constraint = 0.5, STRICT ">" match        (:14, :159)
      - matching: full gt x det IoU matrix, nested-loop greedy scan in
        array-index order (gt outer, det inner), one-to-one via consumed
        flags — NOT score-based                                      (:145-171)
      - ignore regions: GT ignore=True never matches; a prediction
        overlapping a don't-care GT with inter/pred_area > 0.5 becomes
        don't-care itself                                            (:117-127, :156)
      - invalid polygons: silently skipped on both sides             (:90-91, :110-112)
      - empty GT: recall = 1, precision = 0 if preds else 1          (:175-177)
      - empty preds: precision = 0; hmean = 0 when both counts 0     (:180-186)
      - aggregation: evaluate_image returns counts only; combine_results
        sums counts across images -> micro-average precision/recall   (:192-225)
      - per-pair matches are computed but NOT exposed -> the Studio
        diagnostic adapter (backend/evaluation/matching.py) reproduces
        the matching decisions and is verified against official counts
        by scripts/phase06_evaluator_parity.py.

Known environment caveats recorded for reports/limitations:
  - tools/program.py:729-737 sets max_iter = len(valid_dataloader) - 1 on
    Windows (last eval batch skipped); the Studio worker iterates images
    directly and calls evaluate_image per image, so parity is unaffected.
  - Zero-GT images are dropped at dataloader level upstream; the worker
    keeps them and reports them explicitly (spec §13).
  - DBPostProcess emits no confidence scores; prediction records carry
    detection_score = null (spec §13).
"""
from __future__ import annotations

from pathlib import Path

EVALUATOR_FILE = "ppocr/metrics/eval_det_iou.py"
EVALUATOR_CLASS = "DetectionIoUEvaluator"
METRIC_WRAPPER = "ppocr/metrics/det_metric.py:DetMetric"
IOU_CONSTRAINT = 0.5
AREA_PRECISION_CONSTRAINT = 0.5
AGGREGATION = "micro-average (sum of per-image counts, then P/R/hmean)"
MATCHING_POLICY = "index-order greedy one-to-one, strict IoU > 0.5, score-agnostic"


def reference_block(repo_path: Path | None = None) -> dict:
    """Evaluator reference for run manifests/reports; verifies the pinned
    repo actually contains the evaluator file (compatibility, not assumed)."""
    out = {
        "implementation": f"{EVALUATOR_FILE}:{EVALUATOR_CLASS}",
        "metric_wrapper": METRIC_WRAPPER,
        "iou_constraint": IOU_CONSTRAINT,
        "area_precision_constraint": AREA_PRECISION_CONSTRAINT,
        "matching_policy": MATCHING_POLICY,
        "aggregation": AGGREGATION,
        "match_details_exposed_by_official": False,
        "diagnostic_adapter": "backend/evaluation/matching.py:official_reproduce",
        "parity_check": "scripts/phase06_evaluator_parity.py",
    }
    if repo_path is not None:
        p = Path(repo_path) / EVALUATOR_FILE
        out["repo_file_present"] = p.is_file()
        out["repo_file_path"] = str(p)
    return out


def evaluator_available(repo_path: Path | None = None) -> bool:
    if repo_path is None:
        return False
    return (Path(repo_path) / EVALUATOR_FILE).is_file()