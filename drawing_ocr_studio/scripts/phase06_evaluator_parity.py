#!/usr/bin/env python
"""Phase 06A — official-evaluator parity check (spec §11, §16).

Verifies that the pure-Python diagnostic adapter
(``backend.evaluation.matching.official_reproduce`` / ``aggregate_official``)
reproduces the OFFICIAL PaddleOCR detection evaluator
(``ppocr/metrics/eval_det_iou.py`` -> ``DetectionIoUEvaluator``) decision for
decision on deterministic synthetic geometry fixtures:

 * per-image counts (gtCare, detCare, detMatched) must be identical;
 * the micro-average aggregate (precision, recall, hmean) must be identical.

Fixture matrix (Phase 06F item 4) covers: exact TP, TP/FP/FN mixed, strict
IoU boundary, greedy one-to-one index order, duplicate predictions (including
exact duplicates), ignored/don't-care regions, SPLIT (one GT covered by two
preds, neither alone above threshold), MERGE (one pred covering two GTs),
invalid (self-intersecting) and degenerate (zero-area) polygons, empty GT and
empty predictions, and multi-image micro-average aggregation.

Run with the GLOBAL training/inference interpreter (has shapely + paddle repo):

    <global python> scripts/phase06_evaluator_parity.py

Exit code 0 = parity OK, 1 = mismatch.  This script never writes artifacts and
never touches model weights or images.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))

from backend.evaluation.matching import (  # noqa: E402
    OFFICIAL_AREA_PRECISION_CONSTRAINT,
    OFFICIAL_IOU_CONSTRAINT,
    aggregate_official,
    official_reproduce,
)


# ---------------------------------------------------------------------------
# fixtures (deterministic synthetic geometry — no real images involved)
# ---------------------------------------------------------------------------

def rect(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def gt(points, ignore=False):
    return {"points": points, "ignore": ignore}


def pred(points):
    return {"points": points}


def bowtie():
    # properly self-intersecting -> invalid for shapely AND for is_simple
    return [[0, 0], [10, 10], [10, 0], [0, 10]]


CASES: list[dict] = [
    {
        "name": "exact_match",
        "gt": [gt(rect(0, 0, 10, 10))],
        "pred": [pred(rect(0, 0, 10, 10))],
    },
    {
        "name": "iou_exactly_0.5_no_match_strict_gt",
        # Integer coordinates -> exact arithmetic in BOTH shapely and the
        # pure-Python adapter: GT (0,0)-(3,4) area 12, pred (1,0)-(4,4) area 12,
        # intersection 2x4 = 8, union 16 -> IoU = 8/16 = 0.5 exactly.
        # The official criterion is strict (>), so this must NOT match.
        "gt": [gt(rect(0, 0, 3, 4))],
        "pred": [pred(rect(1, 0, 3, 4))],
    },
    {
        "name": "iou_above_0.5_match",
        "gt": [gt(rect(0, 0, 10, 10))],
        "pred": [pred(rect(1, 0, 10, 10))],  # IoU = 9/11 > 0.5
    },
    {
        "name": "ignore_region_dontcare_pred",
        "gt": [gt(rect(0, 0, 10, 10), ignore=True), gt(rect(50, 0, 10, 10))],
        # first pred sits entirely on the ignore GT -> don't-care;
        # second pred matches the care GT.
        "pred": [pred(rect(0, 0, 10, 10)), pred(rect(50, 0, 10, 10))],
    },
    {
        "name": "invalid_polygons_skipped",
        "gt": [gt(bowtie()), gt(rect(0, 0, 10, 10))],
        "pred": [pred(bowtie()), pred(rect(0, 0, 10, 10))],
    },
    {
        "name": "empty_gt_with_preds",
        "gt": [],
        "pred": [pred(rect(0, 0, 5, 5)), pred(rect(20, 0, 5, 5))],
    },
    {
        "name": "empty_preds_with_gt",
        "gt": [gt(rect(0, 0, 10, 10))],
        "pred": [],
    },
    {
        "name": "greedy_index_order_one_to_one",
        # GT0 overlaps both preds; pred0 (earlier index) wins GT0;
        # GT1 then matches pred1.
        "gt": [gt(rect(0, 0, 10, 10)), gt(rect(30, 0, 10, 10))],
        "pred": [pred(rect(0, 0, 10, 10)), pred(rect(5, 0, 10, 10)),
                 pred(rect(30, 0, 10, 10))],
    },
    {
        "name": "duplicate_pred_over_matched_gt",
        "gt": [gt(rect(0, 0, 10, 10))],
        # second pred also overlaps the matched GT heavily -> unmatched FP.
        "pred": [pred(rect(0, 0, 10, 10)), pred(rect(1, 1, 10, 10))],
    },
    {
        # TP=1 (gt0), FP=1 (far pred), FN=2 (gt1, gt2 unmatched).
        "name": "tp_fp_fn_mixed",
        "gt": [gt(rect(0, 0, 10, 10)), gt(rect(50, 0, 10, 10)),
               gt(rect(100, 0, 10, 10))],
        "pred": [pred(rect(1, 0, 10, 10)), pred(rect(150, 0, 10, 10))],
    },
    {
        # SPLIT: one GT covered by two preds; each pred alone stays below the
        # strict IoU threshold against the whole GT (160/400 = 0.4 each) ->
        # GT is FN, both preds are FP.
        "name": "split_gt_two_preds_no_match",
        "gt": [gt(rect(0, 0, 20, 20))],
        "pred": [pred(rect(0, 0, 8, 20)), pred(rect(12, 0, 8, 20))],
    },
    {
        # MERGE: one pred spans two GTs; it matches gt0 (IoU 100/190 > 0.5)
        # but not gt1 (IoU 90/200 <= 0.5) -> gt1 is FN.
        "name": "merge_two_gt_one_pred",
        "gt": [gt(rect(0, 0, 10, 10)), gt(rect(10, 0, 10, 10))],
        "pred": [pred(rect(0, 0, 19, 10))],
    },
    {
        # Exact duplicate: first pred matches, identical second pred is FP.
        "name": "exact_duplicate_pred",
        "gt": [gt(rect(0, 0, 10, 10))],
        "pred": [pred(rect(0, 0, 10, 10)), pred(rect(0, 0, 10, 10))],
    },
    {
        # Degenerate zero-area quads (collinear points): zero-denominator IoU
        # semantics must agree between official evaluator and adapter.
        "name": "degenerate_zero_area_polygons",
        "gt": [gt([[0, 0], [5, 0], [10, 0], [15, 0]]), gt(rect(0, 0, 10, 10))],
        "pred": [pred([[0, 0], [5, 0], [10, 0], [15, 0]]),
                 pred(rect(1, 0, 10, 10))],
    },
    {
        "name": "multi_image_aggregate",
        "multi": True,
        "images": [
            {"gt": [gt(rect(0, 0, 10, 10))], "pred": [pred(rect(0, 0, 10, 10))]},
            {"gt": [gt(rect(0, 0, 10, 10)), gt(rect(0, 20, 10, 10))],
             "pred": [pred(rect(0, 0, 10, 10))]},
            {"gt": [gt(rect(0, 0, 10, 10))], "pred": [pred(rect(100, 100, 4, 4))]},
        ],
    },
]


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def run_official(evaluator_cls, case_images):
    """case_images: list of (gt, pred) lists -> per-image results + aggregate."""
    results = []
    for gts, preds in case_images:
        results.append(evaluator_cls().evaluate_image(gts, preds))
    agg = evaluator_cls().combine_results(results)
    return results, agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=str(STUDIO.parent / "PaddleOCR"),
                    help="PaddleOCR repository path (pinned v3.8.0)")
    args = ap.parse_args()

    repo = Path(args.repo)
    if not (repo / "ppocr" / "metrics" / "eval_det_iou.py").is_file():
        print(f"FAIL: official evaluator not found under {repo}")
        return 1
    sys.path.insert(0, str(repo))
    try:
        from ppocr.metrics.eval_det_iou import DetectionIoUEvaluator  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: cannot import official evaluator: {type(e).__name__}: {e}")
        return 1

    failures: list[str] = []
    print(f"parity: official DetectionIoUEvaluator (iou={OFFICIAL_IOU_CONSTRAINT}, "
          f"area_precision={OFFICIAL_AREA_PRECISION_CONSTRAINT}) vs adapter")
    print(f"{'case':42s} {'gtCare':>7s} {'detCare':>7s} {'matched':>7s}  status")

    for case in CASES:
        if "images" in case:
            images = [(im["gt"], im["pred"]) if isinstance(im, dict) else im
                      for im in case["images"]]
        else:
            images = [(case["gt"], case["pred"])]
        # official
        off_results, off_agg = run_official(
            DetectionIoUEvaluator, [(im[0], im[1]) for im in images])
        # adapter
        per_image = []
        pairs_all = []
        for gts, preds in images:
            repro = official_reproduce(
                gts, preds,
                iou_constraint=OFFICIAL_IOU_CONSTRAINT,
                area_precision_constraint=OFFICIAL_AREA_PRECISION_CONSTRAINT,
            )
            per_image.append(repro)
            pairs_all.extend(repro["pairs"])
        agg = aggregate_official(per_image)

        # per-image count parity
        for i, (off, ad) in enumerate(zip(off_results, per_image)):
            if not (off["gtCare"] == ad["gt_care"]
                    and off["detCare"] == ad["det_care"]
                    and off["detMatched"] == ad["det_matched"]):
                failures.append(
                    f"{case['name']}/image{i}: official counts "
                    f"{off} != adapter {ad['gt_care']}/{ad['det_care']}/{ad['det_matched']}")

        # aggregate parity (float equality with tiny tolerance)
        for key in ("precision", "recall", "hmean"):
            if abs(off_agg[key] - agg[key]) > 1e-12:
                failures.append(
                    f"{case['name']}: aggregate {key} official={off_agg[key]!r} "
                    f"adapter={agg[key]!r}")

        tot_gt = sum(r["gtCare"] for r in off_results)
        tot_det = sum(r["detCare"] for r in off_results)
        tot_m = sum(r["detMatched"] for r in off_results)
        status = "OK" if not any(f.startswith(case["name"]) for f in failures) else "FAIL"
        print(f"{case['name']:42s} {tot_gt:7d} {tot_det:7d} {tot_m:7d}  {status}"
              f"   hmean off={off_agg['hmean']:.6f} ad={agg['hmean']:.6f}")

    # pair-level sanity for the greedy case (adapter exposes pairs, official does not)
    greedy = next(c for c in CASES if c["name"] == "greedy_index_order_one_to_one")
    repro = official_reproduce(greedy["gt"], greedy["pred"])
    if sorted(repro["pairs"]) != [(0, 0), (1, 2)]:
        failures.append(f"greedy pairs unexpected: {repro['pairs']}")
    else:
        print("greedy_index_order pairs: [(0, 0), (1, 2)] OK")

    if failures:
        print("\nPARITY FAILURES:")
        for f in failures:
            print(f"  - {f}")
        print(json.dumps({"parity": "failed", "failures": failures}, indent=2))
        return 1
    print("\nPARITY OK: adapter reproduces official counts and aggregate exactly "
          "on all fixtures.")
    print(json.dumps({"parity": "ok", "cases": len(CASES)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())