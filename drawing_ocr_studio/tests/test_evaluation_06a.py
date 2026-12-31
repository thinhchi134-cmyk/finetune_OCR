"""Phase 06A tests — contracts, geometry/matching adapter, eligibility,
model provenance/contamination, capabilities, evaluator reference.

Deterministic synthetic geometry fixtures with analytically known results
verify the diagnostic adapter; parity against the OFFICIAL evaluator is
verified separately in the worker environment (scripts/phase06_evaluator_parity.py).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.evaluation import contracts, eligibility, evaluator_ref, matching
from backend.evaluation import models_registry as mr


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def test_known_rect_area_and_iou():
    a = rect(0, 0, 4, 2)
    b = rect(2, 0, 6, 2)
    assert matching.poly_area(a) == pytest.approx(8.0)
    assert matching.intersection_area(a, b) == pytest.approx(4.0)
    assert matching.iou(a, b) == pytest.approx(4.0 / 12.0)


def test_concave_lshape_intersection():
    l = [[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]]
    r = rect(0, 0, 2, 2)
    assert matching.poly_area(l) == pytest.approx(5.0)
    assert matching.intersection_area(l, r) == pytest.approx(3.0)
    assert matching.iou(l, r) == pytest.approx(3.0 / 6.0)


def test_disjoint_and_identical():
    a = rect(0, 0, 1, 1)
    b = rect(5, 5, 6, 6)
    assert matching.intersection_area(a, b) == 0.0
    assert matching.iou(a, a) == pytest.approx(1.0)


def test_is_simple_rejects_bowtie():
    assert not matching.is_simple([[0, 0], [2, 2], [2, 0], [0, 2]])
    assert matching.is_simple(rect(0, 0, 1, 1))
    assert not matching.is_simple([[0, 0], [1, 1]])


def test_oriented_height_rotated():
    # 60x10 rectangle rotated 90 deg -> oriented height stays 10
    h = matching.oriented_height(rect(0, 0, 10, 60))
    assert h == pytest.approx(10.0, rel=1e-6)


# --------------------------------------------------------------------------
# official matching reproduction
# --------------------------------------------------------------------------

def test_reproduce_perfect_match():
    gts = [{"points": rect(0, 0, 10, 4)}, {"points": rect(0, 10, 10, 14)}]
    preds = [{"points": rect(0, 0, 10, 4)}, {"points": rect(0, 10, 10, 14)}]
    r = matching.official_reproduce(gts, preds)
    assert r["pairs"] == [(0, 0), (1, 1)]
    assert (r["gt_care"], r["det_care"], r["det_matched"]) == (2, 2, 2)
    m = r["metrics"]
    assert m["precision"] == m["recall"] == m["hmean"] == 1.0
    assert (m["tp"], m["fp"], m["fn"]) == (2, 0, 0)


def test_reproduce_fp_and_fn():
    gts = [{"points": rect(0, 0, 10, 4)}]
    preds = [{"points": rect(50, 50, 60, 54)}]
    r = matching.official_reproduce(gts, preds)
    assert r["pairs"] == []
    m = r["metrics"]
    assert (m["tp"], m["fp"], m["fn"]) == (0, 1, 1)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["hmean"] == 0.0


def test_reproduce_duplicate_prediction():
    gts = [{"points": rect(0, 0, 10, 4)}]
    preds = [{"points": rect(0, 0, 10, 4)}, {"points": rect(0, 0, 10, 4)}]
    r = matching.official_reproduce(gts, preds)
    assert r["det_matched"] == 1
    assert r["metrics"]["fp"] == 1


def test_reproduce_ignore_regions():
    gts = [{"points": rect(0, 0, 10, 4), "ignore": True}]
    preds = [{"points": rect(0, 0, 10, 4)}]
    r = matching.official_reproduce(gts, preds)
    # pred overlapping the don't-care GT with inter/pred_area > 0.5 becomes
    # don't-care itself (official :117-127) -> det_care = 0
    assert r["gt_care"] == 0 and r["det_care"] == 0 and r["det_matched"] == 0
    assert r["dontcare_pred_indices"] == [0]
    assert r["metrics"]["recall"] == 1.0
    assert r["metrics"]["precision"] == 1.0  # official: no care preds
    r2 = matching.official_reproduce(gts, [])
    assert r2["metrics"]["precision"] == 1.0 and r2["metrics"]["hmean"] == 1.0


def test_reproduce_invalid_polygons_skipped():
    gts = [{"points": [[0, 0], [2, 2], [2, 0], [0, 2]]}, {"points": rect(0, 0, 4, 4)}]
    preds = [{"points": rect(0, 0, 4, 4)}, {"points": [[9, 9], [11, 11], [11, 9], [9, 11]]}]
    r = matching.official_reproduce(gts, preds)
    assert r["invalid_gt_indices"] == [0]
    assert r["invalid_pred_indices"] == [1]
    assert r["gt_care"] == 1 and r["det_care"] == 1 and r["det_matched"] == 1


def test_reproduce_empty_sides():
    r = matching.official_reproduce([], [])
    assert r["metrics"]["precision"] == 1.0 and r["metrics"]["hmean"] == 1.0
    r = matching.official_reproduce([], [{"points": rect(0, 0, 1, 1)}])
    assert r["metrics"]["precision"] == 0.0
    r = matching.official_reproduce([{"points": rect(0, 0, 1, 1)}], [])
    assert r["metrics"]["recall"] == 0.0


def test_reproduce_threshold_strictness_selfconsistent():
    gts = [{"points": rect(0, 0, 4, 2)}]
    for shift in (0.0, 1.0, 1.6, 2.0, 3.0):
        p = rect(shift, 0, 4 + shift, 2)
        r = matching.official_reproduce(gts, [{"points": p}])
        expected = matching.iou(gts[0]["points"], p) > matching.OFFICIAL_IOU_CONSTRAINT
        assert (r["det_matched"] == 1) is expected, f"shift={shift}"


def test_aggregate_micro_average():
    per = [
        {"gt_care": 2, "det_care": 3, "det_matched": 2},
        {"gt_care": 4, "det_care": 2, "det_matched": 1},
    ]
    agg = matching.aggregate_official(per)
    assert (agg["gt_care"], agg["det_care"], agg["det_matched"]) == (6, 5, 3)
    assert agg["precision"] == pytest.approx(3 / 5)
    assert agg["recall"] == pytest.approx(3 / 6)


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------

def test_diagnostics_split():
    gt = rect(0, 0, 10, 4)
    p1, p2 = rect(0, 0, 5, 4), rect(5, 0, 10, 4)
    r = matching.official_reproduce([{"points": gt}], [{"points": p1}, {"points": p2}])
    recs = matching.classify_diagnostics([{"points": gt}], [{"points": p1}, {"points": p2}], r)
    gt_recs = [x for x in recs if x["side"] == "gt" and "split_detection" in x["categories"]]
    assert len(gt_recs) == 1
    assert gt_recs[0]["evidence"]["split_pred_indices"] == [0, 1]


def test_diagnostics_merge():
    gts = [{"points": rect(0, 0, 6, 4)}, {"points": rect(4, 0, 10, 4)}]
    preds = [{"points": rect(0, 0, 10, 4)}]
    r = matching.official_reproduce(gts, preds)
    recs = matching.classify_diagnostics(gts, preds, r)
    merge = [x for x in recs if "merged_detection" in x["categories"]]
    assert len(merge) == 1 and merge[0]["side"] == "pred"


def test_diagnostics_duplicate_and_partial():
    gt1 = rect(0, 0, 20, 4)
    gt2 = rect(100, 0, 120, 4)
    preds = [{"points": rect(0, 0, 20, 4)},    # matched
             {"points": rect(0, 0, 20, 4)},    # duplicate of matched gt1
             {"points": rect(100, 0, 110, 4)}]  # partial of gt2 (iou 0.333 < 0.5)
    gts = [{"points": gt1}, {"points": gt2}]
    r = matching.official_reproduce(gts, preds)
    assert r["det_matched"] == 1
    recs = matching.classify_diagnostics(gts, preds, r)
    dup = [x for x in recs if "duplicate_detection" in x["categories"] and x["side"] == "pred"]
    part = [x for x in recs if "partial_detection" in x["categories"] and x["side"] == "pred"]
    assert [x["index"] for x in dup] == [1]
    assert [x["index"] for x in part] == [2]


def test_diagnostics_localization():
    gt = rect(0, 0, 10, 4)
    pred = rect(1.5, 0, 11.5, 4)  # iou ~ 8.5/11.5 < 0.8 but matched? iou>0.5 yes
    r = matching.official_reproduce([{"points": gt}], [{"points": pred}])
    assert r["det_matched"] == 1
    recs = matching.classify_diagnostics([{"points": gt}], [{"points": pred}], r)
    loc = [x for x in recs if "localization_error" in x["categories"]]
    assert len(loc) == 1


def test_diagnostics_uncertain_when_ambiguous():
    gt = rect(0, 0, 10, 4)
    pred = rect(9, 3, 12, 5)  # small overlap, no category threshold met
    r = matching.official_reproduce([{"points": gt}], [{"points": pred}])
    recs = matching.classify_diagnostics([{"points": gt}], [{"points": pred}], r)
    unc = [x for x in recs if "uncertain" in x["categories"]]
    assert len(unc) == 1


# --------------------------------------------------------------------------
# eligibility
# --------------------------------------------------------------------------

def _make_version(tmp_path: Path, *, val_rows, checksums=True,
                  validation_report="{}", config="{}") -> SimpleNamespace:
    vdir = tmp_path / "datasets" / "ds1" / "v1"
    (vdir / "det" / "images").mkdir(parents=True)
    lines = []
    for name, polys in val_rows:
        Image.new("RGB", (64, 32), "white").save(vdir / "det" / "images" / name)
        lines.append(f"images/{name}\t{json.dumps(polys)}")
    (vdir / "det" / "val.txt").write_text("\n".join(lines), encoding="utf-8")
    (vdir / "split_manifest.json").write_text(
        json.dumps({"train": ["images/other.png"], "val": [n for n, _ in val_rows],
                    "test": []}), encoding="utf-8")
    (vdir / "validation_report.json").write_text(validation_report, encoding="utf-8")
    if checksums:
        from backend.training.environment import sha256_file
        ck = {}
        for p in sorted(vdir.rglob("*")):
            if p.is_file() and p.name not in ("checksums.json",):
                ck[str(p.relative_to(vdir)).replace("\\", "/")] = sha256_file(p)
        (vdir / "checksums.json").write_text(json.dumps(ck), encoding="utf-8")
    return SimpleNamespace(dataset_dir=str(vdir), validation_report=validation_report,
                           config=config, dataset_id="ds1", version_label="v1")


def test_eligibility_ok_and_blocking(tmp_path):
    good = [{"transcription": "text", "points": rect(1, 1, 30, 20)}]
    bad_poly = [[0, 0], [20, 20], [20, 0], [0, 20]]
    empty = []
    v = _make_version(tmp_path, val_rows=[
        ("a.png", good),
        ("b.png", [{"transcription": "text", "points": bad_poly}]),
        ("c.png", empty),
    ])
    rep = eligibility.check_eligibility(v, "val")
    reasons = {e["reason"] for e in rep["blocking_errors"]}
    assert "invalid_ground_truth_polygon" in reasons
    assert "no_ground_truth" in reasons
    assert not rep["ok"]
    assert rep["counts"]["images"] == 3

    v2 = _make_version(tmp_path / "x", val_rows=[("a.png", good)])
    rep2 = eligibility.check_eligibility(v2, "val")
    assert rep2["ok"] and not rep2["blocking_errors"]


def test_eligibility_checksum_mismatch(tmp_path):
    good = [{"transcription": "text", "points": rect(1, 1, 30, 20)}]
    v = _make_version(tmp_path, val_rows=[("a.png", good)])
    vdir = Path(v.dataset_dir)
    ck_path = vdir / "checksums.json"
    ck = json.loads(ck_path.read_text(encoding="utf-8"))
    ck["det/val.txt"] = "0" * 64
    ck_path.write_text(json.dumps(ck), encoding="utf-8")
    rep = eligibility.check_eligibility(v, "val")
    assert any(e["reason"] == "checksum_integrity" for e in rep["blocking_errors"])


def test_eligibility_partition_empty(tmp_path):
    v = _make_version(tmp_path, val_rows=[])
    rep = eligibility.check_eligibility(v, "val")
    assert any(e["reason"] == "partition_empty" for e in rep["blocking_errors"])


# --------------------------------------------------------------------------
# models registry / contamination
# --------------------------------------------------------------------------

class _StubQuery:
    def __init__(self, row):
        self._row = row

    def filter(self, *a, **k):
        return self

    def one_or_none(self):
        return self._row


class _StubSession:
    def __init__(self, row=None):
        self._row = row

    def query(self, *m):
        return _StubQuery(self._row)


def _make_exported_model(tmp_path: Path, run_id: str, test_only=True):
    from backend.config import Settings
    settings = Settings(workspace=tmp_path / "ws")
    run_dir = settings.training_runs_dir / run_id
    inf = run_dir / "export" / "inference_model"
    inf.mkdir(parents=True)
    (inf / "inference.json").write_text("{}", encoding="utf-8")
    (inf / "inference.pdiparams").write_bytes(b"\x00\x01")
    (inf / "inference.yml").write_text("model_name: PP-OCRv5_server_det\n", encoding="utf-8")
    (run_dir / "export" / "export_report.json").write_text(json.dumps({
        "checkpoint": {"path": str(run_dir / "output" / "best_accuracy.pdparams"),
                       "sha256": "ab" * 32},
    }), encoding="utf-8")
    return settings, run_dir


def test_models_discovery_and_test_only(tmp_path):
    settings, run_dir = _make_exported_model(tmp_path, "smoke_x1")
    row = SimpleNamespace(test_only=True, kind="smoke", dataset_id=None, dataset_version=None)
    models = mr.discover_models(_StubSession(row), settings)
    assert len(models) == 1
    m = models[0]
    assert m["model_id"] == "ft:smoke_x1"
    assert m["test_only"] is True and m["production_candidate"] is False
    assert m["needs_prepare_export"] is False
    assert m["inference_artifact_hashes"]["inference_json"]


def test_contamination_detection(tmp_path):
    settings, run_dir = _make_exported_model(tmp_path, "real_x2")
    row = SimpleNamespace(test_only=False, kind="real",
                          dataset_id="ds1", dataset_version="v1")
    models = mr.discover_models(_StubSession(row), settings)
    cont = mr.contamination_report(_StubSession(row), settings, models, "ds1", "v1")
    assert cont[0]["contaminated"] is True and cont[0]["independence"] == "contaminated"
    cont2 = mr.contamination_report(_StubSession(row), settings, models, "ds2", "v9")
    assert cont2[0]["contaminated"] is False and cont2[0]["independence"] == "established"


# --------------------------------------------------------------------------
# contracts / capabilities / evaluator reference
# --------------------------------------------------------------------------

def _cfg(**kw):
    base = dict(
        dataset_id="ds1", dataset_version="v1", partition="val", mode="A",
        models=[contracts.ModelSelection(model_id="m1")], baseline_model_id="m1",
    )
    base.update(kw)
    return contracts.EvalConfig(**base)


def test_contracts_mode_a_forbids_per_model_config():
    cfg = _cfg(models=[contracts.ModelSelection(model_id="m1", config={"thresh": 0.4})])
    errs = contracts.config_errors(cfg, {"m1"})
    assert any("mode A forbids" in e for e in errs)


def test_contracts_mode_b_requires_configs():
    cfg = _cfg(mode="B")
    errs = contracts.config_errors(cfg, {"m1"})
    assert any("mode B requires" in e for e in errs)


def test_contracts_test_partition_requires_authorization():
    cfg = _cfg(partition="test")
    errs = contracts.config_errors(cfg, {"m1"})
    assert any("authorization" in e for e in errs)
    cfg2 = _cfg(partition="test", test_authorization={"authorized": True, "note": "frozen config"})
    assert contracts.config_errors(cfg2, {"m1"}) == []


def test_contracts_resolution_benchmark_val_only():
    cfg = _cfg(partition="test", test_authorization={"authorized": True, "note": "x"},
               resolution_benchmark={"enabled": True, "candidates": [1920]})
    errs = contracts.config_errors(cfg, {"m1"})
    assert any("validation-only" in e for e in errs)


def test_contracts_unknown_model_and_baseline():
    cfg = _cfg(baseline_model_id="nope")
    errs = contracts.config_errors(cfg, {"m1"})
    assert any("baseline_model_id" in e for e in errs)
    errs = contracts.config_errors(_cfg(models=[contracts.ModelSelection("zz")]), {"m1"})
    assert any("unknown model_id" in e for e in errs)


def test_capabilities_report_shape():
    cap = contracts.capabilities_report()
    assert set(cap) == {"supported", "unsupported"}
    assert "confidence_scores" in cap["unsupported"]
    assert "map" in cap["unsupported"]
    assert cap["supported"]["postprocess"]["box_type"] == ["quad", "poly"]


def test_evaluator_reference_points_at_pinned_repo():
    repo = Path(__file__).resolve().parents[2] / "PaddleOCR"
    block = evaluator_ref.reference_block(repo if repo.is_dir() else None)
    assert block["iou_constraint"] == 0.5
    assert block["match_details_exposed_by_official"] is False
    if repo.is_dir():
        assert block["repo_file_present"] is True

def test_parity_fixture_matrix_adapter_counts():
    """Phase 06F item 4: adapter side of the official parity fixture matrix.

    The official side (DetectionIoUEvaluator) is compared case-by-case by
    ``scripts/phase06_evaluator_parity.py`` (global python; 15/15 OK on
    2026-12-30).  These expectations pin the adapter without paddle/GPU.
    """
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / \
        "phase06_evaluator_parity.py"
    spec = importlib.util.spec_from_file_location("parity_fixtures", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    expected = {
        "tp_fp_fn_mixed": (3, 2, 1),
        "split_gt_two_preds_no_match": (1, 2, 0),
        "merge_two_gt_one_pred": (2, 1, 1),
        "exact_duplicate_pred": (1, 2, 1),
        "degenerate_zero_area_polygons": (1, 1, 1),
        "ignore_region_dontcare_pred": (1, 1, 1),
        "empty_preds_with_gt": (1, 0, 0),
    }
    names = {c["name"] for c in mod.CASES}
    # required matrix coverage (Phase 06F item 4)
    assert {"tp_fp_fn_mixed", "split_gt_two_preds_no_match",
            "merge_two_gt_one_pred", "exact_duplicate_pred",
            "duplicate_pred_over_matched_gt", "ignore_region_dontcare_pred",
            "invalid_polygons_skipped", "degenerate_zero_area_polygons",
            "empty_gt_with_preds", "empty_preds_with_gt"} <= names
    for case in mod.CASES:
        if case["name"] not in expected:
            continue
        repro = matching.official_reproduce(case["gt"], case["pred"])
        got = (repro["gt_care"], repro["det_care"], repro["det_matched"])
        assert got == expected[case["name"]], \
            f"{case['name']}: adapter {got} != expected {expected[case['name']]}"
