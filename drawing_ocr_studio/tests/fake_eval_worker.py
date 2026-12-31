"""Fake evaluation worker for Phase 06D tests — no paddle, no GPU.

Replicates the contract of ``scripts/phase06_eval_worker.py`` exactly where
the orchestrator interacts with it:

* reads the run config from ``--config <path>``;
* writes ``progress.json`` (atomic tmp→replace) with
  ``{stage, message, current_model, processed, total, failed}``;
* honours ``<run_dir>/CANCEL`` → exit 130;
* writes ``evaluation_report.json``, ``hard_cases.json`` and per-model
  artifacts under ``models/<model_dir_name(model_id)>/``;
* exit codes: 0 success, 1 failure.

Behaviour is selected with the ``FAKE_EVAL_MODE`` environment variable:
``ok`` (default) | ``fail`` (exit 1 after initializing) | ``slow``
(1.5 s per image so cancellation can be exercised).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

PNG_1x1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c626001000000ffff03000006000557bfabd4000000"
    "0049454e44ae426082"
)

OVERLAY_NAMES = (
    "01_ground_truth", "02_predictions", "03_evaluation_overlay",
    "04_false_positives", "05_false_negatives", "06_geometry_errors",
)


def model_dir_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)


def write_progress(run_dir: Path, **kw) -> None:
    data = {"stage": "initializing", "message": "", "current_model": "",
            "processed": 0, "total": 0, "failed": 0,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    data.update(kw)
    tmp = run_dir / "progress.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(run_dir / "progress.json")


def main() -> int:
    if "--config" not in sys.argv:
        print("fake_eval_worker: --config is required", file=sys.stderr)
        return 1
    cfg_path = Path(sys.argv[sys.argv.index("--config") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    run_dir = Path(cfg["run_dir"])
    run_id = cfg.get("run_id", "fake")
    mode = os.environ.get("FAKE_EVAL_MODE", "ok")
    models = cfg.get("models") or []
    ds_cfg = cfg.get("dataset") or {}
    part = ds_cfg.get("partition", "val")
    txt = Path(ds_cfg.get("version_dir", ".")) / "det" / f"{part}.txt"
    images = [line.split("\t")[0] for line in
              txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = len(images)

    write_progress(run_dir, stage="initializing", message="fake worker start")
    if mode == "fail":
        print("fake worker: injected failure", flush=True)
        return 1

    for m in models:
        mid = m["model_id"]
        mdir = run_dir / "models" / model_dir_name(mid)
        (mdir / "overlays").mkdir(parents=True, exist_ok=True)
        write_progress(run_dir, stage="warming_up", current_model=mid,
                       message=f"warmup {mid}", total=total)
        processed = 0
        for img in images:
            if (run_dir / "CANCEL").exists():
                print(json.dumps({"verdict": "CANCELLED"}), flush=True)
                return 130
            if mode == "slow":
                time.sleep(1.5)
            stem = Path(img).stem
            ovl = mdir / "overlays" / stem
            ovl.mkdir(parents=True, exist_ok=True)
            for name in OVERLAY_NAMES:
                (ovl / f"{name}.png").write_bytes(PNG_1x1)
            processed += 1
            write_progress(run_dir, stage="evaluating", current_model=mid,
                           message=f"evaluating {mid} {processed}/{total}",
                           processed=processed, total=total, failed=0)
        per_image = [{"image_id": Path(img).name,
                      "official": {"precision": 1.0, "recall": 0.5,
                                   "hmean": 0.6667},
                      "adapter": {"gt_care": 1, "det_care": 1,
                                  "det_matched": 0, "metrics": {}}}
                     for img in images]
        (mdir / "per_image_metrics.json").write_text(
            json.dumps(per_image), encoding="utf-8")
        (mdir / "official_metrics.json").write_text(
            json.dumps({"precision": 1.0, "recall": 0.5, "hmean": 0.6667}),
            encoding="utf-8")
        (mdir / "error_registry.json").write_text(json.dumps([{
            "error_id": f"{mid}:{Path(images[0]).stem}:gt0",
            "image_id": Path(images[0]).name,
            "model_id": mid, "side": "gt", "index": 0,
            "categories": ["missed"], "evidence": {},
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "review_status": "pending", "review_labels": None,
        }]), encoding="utf-8")

    for stage in ("matching", "analyzing", "generating_artifacts", "verifying"):
        write_progress(run_dir, stage=stage, message=stage)
        time.sleep(0.05)

    summaries = [{"model_id": m["model_id"], "name": m.get("name"),
                  "kind": m.get("kind"), "test_only": m.get("test_only"),
                  "official": {"precision": 1.0, "recall": 0.5,
                               "hmean": 0.6667},
                  "counts": {"predictions": total}, "complete": True,
                  "warnings": []} for m in models]
    report = {
        "run_id": run_id,
        "dataset": {"dataset_id": ds_cfg.get("dataset_id"),
                    "version": ds_cfg.get("version"), "partition": part},
        "models": summaries,
        "comparison": {"baseline": cfg.get("baseline_model_id")},
        "hard_case_count": 1,
        "complete": True,
        "generated_utc": "fake",
    }
    (run_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "hard_cases.json").write_text(json.dumps({
        "note": "fake hard-case queue (mirrors the real worker's envelope)",
        "generated_utc": "fake",
        "total": 1,
        "cases": [{
            "priority": 1, "category": "missed_by_all_models",
            "image_id": Path(images[0]).name,
            "image_path": str(Path(ds_cfg.get("images_dir", ".")) / images[0]),
            "gt_index": 0, "gt_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "gt_oriented_height": 1,
            "model_ids": [m["model_id"] for m in models], "evidence": {},
            "provenance": {}, "review_status": "pending",
        }],
    }), encoding="utf-8")

    write_progress(run_dir, stage="completed", message="report written",
                   processed=total, total=total)
    print(json.dumps({"verdict": "COMPLETED",
                      "models": [m["model_id"] for m in models],
                      "complete": True}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())