"""Phase 06F focused tests — hard-case counting/dedup (item 6) without
paddle/GPU.  Official-side behavior (parity matrix, benchmark fields, TP/FP/FN
registry statuses) is verified by ``scripts/phase06_evaluator_parity.py`` and
by the live E2E run recorded in ``docs/IMPLEMENTATION_STATUS.md``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from backend.evaluation.contracts import model_dir_name

STUDIO = Path(__file__).resolve().parents[1]


def _worker():
    spec = importlib.util.spec_from_file_location(
        "phase06_eval_worker", STUDIO / "scripts" / "phase06_eval_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summaries(models, matches):
    out = []
    for m in models:
        out.append({
            "model_id": m,
            "images_meta": [{"image_id": "img.png", "width": 640, "height": 480,
                             "ratio_h": 1.0, "ratio_w": 1.0,
                             "input_dims": [640, 480], "pad": [0, 0],
                             "category": None}],
            "per_image_repro": [{
                "pairs": matches.get(m, []), "gt_care": 2,
                "det_care": len(matches.get(m, [])),
                "det_matched": len(matches.get(m, [])),
            }],
        })
    return out


def _labels():
    return [{"image": "img.png", "polygons": [
        {"points": [[0, 0], [40, 0], [40, 20], [0, 20]], "ignore": False},
        {"points": [[0, 0], [12, 0], [12, 8], [0, 8]], "ignore": False},
    ]}]


def _setup(tmp_path, models):
    w = _worker()
    (tmp_path / "models").mkdir(exist_ok=True)
    for m in models:
        d = tmp_path / "models" / model_dir_name(m)
        d.mkdir(exist_ok=True)
        (d / "error_registry.json").write_text("[]", encoding="utf-8")
    cfg = {"baseline_model_id": models[0],
           "dataset": {"images_dir": str(tmp_path), "dataset_id": "ds",
                       "version": "v1", "partition": "val"}}
    return w, cfg


def test_hard_cases_one_slot_per_missed_gt(tmp_path):
    """Every missed GT gets exactly one queue slot; the small-text rule must
    not re-queue a GT that already has a priority-1/2 case."""
    w, cfg = _setup(tmp_path, ["m1", "m2"])
    hc = w.build_hard_cases(_summaries(["m1", "m2"], {}), cfg, tmp_path,
                            _labels())
    assert hc["total"] == 2
    keys = {(c["priority"], c["category"], c["gt_index"]) for c in hc["cases"]}
    assert (1, "missed_by_all_models", 0) in keys
    assert (1, "missed_by_all_models", 1) in keys
    small = next(c for c in hc["cases"] if c["gt_index"] == 1)
    assert small["evidence"]["small_text"] is True
    assert small["evidence"]["small_text_threshold_px"] == 16
    assert not any(c["category"] == "small_text_failure" for c in hc["cases"])


def test_hard_cases_small_text_not_requeued_after_priority_1(tmp_path):
    w, cfg = _setup(tmp_path, ["m1", "m2"])
    hc = w.build_hard_cases(_summaries(["m1", "m2"], {"m1": [(0, 0)]}),
                            cfg, tmp_path, _labels())
    keys = [(c["priority"], c["category"], c["gt_index"]) for c in hc["cases"]]
    assert (2, "regression_vs_baseline", 0) in keys
    assert (1, "missed_by_all_models", 1) in keys
    assert (3, "small_text_failure", 1) not in keys
    assert hc["total"] == 2


def test_hard_cases_repeated_diagnostics_dedup(tmp_path):
    w, cfg = _setup(tmp_path, ["m1"])
    reg = [
        {"image_id": "img.png", "side": "pred", "index": 0,
         "categories": ["localization_error"], "evidence": {}},
        {"image_id": "img.png", "side": "pred", "index": 1,
         "categories": ["localization_error"], "evidence": {}},
    ]
    d = tmp_path / "models" / model_dir_name("m1")
    (d / "error_registry.json").write_text(json.dumps(reg), encoding="utf-8")
    hc = w.build_hard_cases(
        _summaries(["m1"], {"m1": [(0, 0), (0, 1)]}), cfg, tmp_path, _labels())
    p4 = [c for c in hc["cases"] if c["priority"] == 4]
    assert len(p4) == 1
    assert p4[0]["evidence"]["count"] == 2