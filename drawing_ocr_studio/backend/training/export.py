"""Phase 05D — checkpoint validation + official inference export.

Exports a finished run's DET checkpoint into an inference model with the
OFFICIAL tools (``tools/export_model.py``) and verifies it by running
inference (``tools/infer_det.py``) on fixture images, then extracting the
predicted polygons in ORIGINAL image coordinates from the official result
file (TSV: ``<image>\\t[{"transcription": "", "points": [[x,y], ...]}, ...]``).

REC runs (Phase 06 B2) export through the same official tool — the exported
inference model is the CTC branch only (MultiHead returns ``ctc_out`` in eval
mode, PostProcess CTCLabelDecode) — but skip the det inference verification:
rec reading quality is checked by the evaluation pipeline (06E) /
``tools/infer_rec.py``, not by ``infer_det.py``.

Everything heavy runs in SUBPROCESSES with the approved training interpreter
(the backend never imports paddle). All artifacts are written under
``<run_dir>/export/`` and summarised in ``export_report.json``; runs flagged
``test_only`` (synthetic smoke) always produce TEST-ONLY marked artifacts and
are never production candidates.

Nothing here modifies the official repo, the run config semantics, or the
checkpoint: export/inference receive the run's own ``config_run.yml`` plus
runtime-only ``-o`` overrides (``save_inference_dir`` / ``pretrained_model`` /
``infer_img`` / ``save_res_path``), exactly like the training launch.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from ..config import Settings
from ..database.models import TrainingRun
from .environment import sha256_file

EXPORT_TIMEOUT_S = 1800.0
INFER_TIMEOUT_S = 1800.0
MAX_FIXTURES = 3
COORD_TOLERANCE_PX = 6.0


class ExportError(RuntimeError):
    pass


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_checkpoint(run: TrainingRun, requested: str = "") -> str:
    """Pick the checkpoint to export: requested > best_checkpoint > latest."""
    candidates = [requested] if requested else []
    try:
        best = json.loads(run.best_checkpoint or "{}")
        candidates.append(best.get("path") or "")
    except ValueError:
        pass
    candidates.append(str(Path(run.run_dir) / "output" / "latest.pdparams"))
    for c in candidates:
        if c and Path(c).is_file() and Path(c).stat().st_size > 0:
            return c
    raise ExportError(
        "no usable checkpoint (best/latest .pdparams missing); run must be "
        "completed with at least one saved checkpoint"
    )


def resolve_fixtures(
    session,
    run: TrainingRun,
    fixture_image_ids: list[str] | None = None,
    max_fixtures: int = MAX_FIXTURES,
) -> list[str]:
    """Fixtures for inference verification.

    Priority: explicit image ids (DB ``Image.stored_path``) → dataset val
    split images (real runs) → synthetic images (smoke runs).
    """
    from sqlalchemy import select

    from ..database.models import DatasetVersion, Image

    if fixture_image_ids:
        out: list[str] = []
        for img_id in fixture_image_ids[:max_fixtures]:
            img = session.get(Image, img_id)
            if img and Path(img.stored_path).is_file():
                out.append(img.stored_path)
        if not out:
            raise ExportError("none of the requested fixture image ids resolve "
                              "to existing files")
        return out

    if run.kind == "real" and run.dataset_id and run.dataset_version:
        ver = session.scalars(
            select(DatasetVersion).where(
                DatasetVersion.dataset_id == run.dataset_id,
                DatasetVersion.version_label == run.dataset_version,
            )
        ).first()
        if ver is not None:
            det = Path(ver.dataset_dir) / "det"
            val_p = det / "val.txt"
            if val_p.is_file():
                out = []
                for line in val_p.read_text(encoding="utf-8").splitlines():
                    rel = line.split("\t", 1)[0].strip()
                    p = det / rel
                    if p.is_file():
                        out.append(str(p))
                    if len(out) >= max_fixtures:
                        break
                if out:
                    return out

    synth = Path(run.run_dir) / "data" / "det" / "images"
    if synth.is_dir():
        out = sorted(str(p) for p in synth.glob("*.png"))[:max_fixtures]
        if out:
            return out
    raise ExportError("no fixture images available for inference verification")


def _run_tool(
    settings: Settings,
    tool: str,
    extra_opts: list[str],
    config_path: Path,
    log_path: Path,
    timeout: float,
) -> dict:
    """Run an official PaddleOCR tool as a subprocess; returns {rc, seconds, log}."""
    repo = settings.training_repo_path
    cmd = [
        settings.training_python,
        str(repo / "tools" / tool),
        "-c",
        str(config_path),
        "-o",
        *extra_opts,
    ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                timeout=timeout,
            )
        rc: int | None = proc.returncode
    except subprocess.TimeoutExpired:
        rc = None
    return {"rc": rc, "seconds": round(time.time() - t0, 1), "log": str(log_path),
            "command": cmd}


def _parse_pred_txt(path: Path) -> dict[str, list]:
    """Official infer_det result file: ``<image path>\\t<json boxes>`` lines."""
    results: dict[str, list] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        file_name, _, payload = line.partition("\t")
        try:
            boxes = json.loads(payload)
        except ValueError:
            boxes = []
        results[file_name.strip()] = boxes
    return results


def export_and_verify(
    settings: Settings,
    run: TrainingRun,
    session,
    checkpoint_path: str = "",
    fixtures: list[str] | None = None,
) -> dict:
    """Full 05D flow: validate ckpt → export inference model → verify on
    fixtures → polygons in original coordinates → export_report.json.

    Raises ExportError on any blocking failure. Returns the report dict (also
    persisted to ``<run_dir>/export/export_report.json``).
    """
    if run.status not in ("completed",):
        raise ExportError(
            f"export requires a completed run (status={run.status}); smoke runs "
            "may only export after completing successfully"
        )
    run_dir = Path(run.run_dir)
    config_path = run_dir / "config_run.yml"
    if not config_path.is_file():
        raise ExportError(f"run config missing: {config_path}")
    task = run.task or "det"

    ckpt = resolve_checkpoint(run, checkpoint_path)
    export_dir = run_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "status": "running",
        "run_id": run.run_id,
        "kind": run.kind,
        "task": task,
        "test_only": bool(run.test_only),
        "verified_utc": _utcnow_iso(),
        "checkpoint": {
            "path": ckpt,
            "size_bytes": Path(ckpt).stat().st_size,
            "sha256": sha256_file(Path(ckpt)),
        },
        "config": str(config_path),
        "fixtures": [],
    }

    # ---- 1. official export (tools/export_model.py)
    inference_dir = export_dir / "inference_model"
    exp = _run_tool(
        settings,
        "export_model.py",
        [
            f"Global.save_inference_dir={inference_dir}",
            f"Global.pretrained_model={ckpt}",
        ],
        config_path,
        export_dir / "export.log",
        EXPORT_TIMEOUT_S,
    )
    report["export_step"] = {"rc": exp["rc"], "seconds": exp["seconds"]}
    if exp["rc"] != 0:
        report["status"] = "failed"
        report["error"] = f"export_model.py exit code {exp['rc']} (see export.log)"
        _persist(run_dir, report)
        raise ExportError(report["error"])

    # ---- 2. verify artifacts exist and are non-empty
    artifacts = []
    for p in sorted(inference_dir.rglob("*")):
        if p.is_file():
            artifacts.append(
                {"path": str(p), "size_bytes": p.stat().st_size}
            )
    has_params = any(a["path"].endswith(".pdiparams") and a["size_bytes"] > 0
                     for a in artifacts)
    has_program = any(
        a["path"].endswith((".pdmodel", ".json")) and a["size_bytes"] > 0
        for a in artifacts
    )
    report["artifacts"] = artifacts
    if not (has_params and has_program):
        report["status"] = "failed"
        report["error"] = (
            "inference artifacts incomplete: need non-empty *.pdiparams and "
            "*.pdmodel/*.json"
        )
        _persist(run_dir, report)
        raise ExportError(report["error"])

    # ---- 2b. rec MVP (Phase 06 B2): export + artifact check only.
    # tools/infer_det.py cannot verify a rec model; rec reading quality is
    # verified by the evaluation pipeline (06E) / tools/infer_rec.py instead.
    # The exported rec inference model is the CTC branch only (MultiHead
    # forward returns ctc_out in eval mode), PostProcess CTCLabelDecode.
    if task == "rec":
        if run.test_only:
            (export_dir / "TEST_ONLY.txt").write_text(
                "TEST-ONLY ARTIFACTS\n"
                "Produced from a synthetic smoke run (kind=smoke, "
                "test_only=True).\n"
                "Never a production model candidate.\n",
                encoding="utf-8",
            )
        report["status"] = "ok"
        report["inference_verification"] = (
            "skipped: rec MVP export validates artifacts only; verify reading "
            "quality with the evaluation pipeline or tools/infer_rec.py"
        )
        report["n_fixtures"] = 0
        report["n_polygons_total"] = 0
        _persist(run_dir, report)
        return report

    # ---- 3. inference verification on fixtures (tools/infer_det.py)
    if fixtures is None:
        fixtures = resolve_fixtures(session, run)
    fixtures = [f for f in fixtures if Path(f).is_file()]
    if not fixtures:
        report["status"] = "failed"
        report["error"] = "no fixture images resolved"
        _persist(run_dir, report)
        raise ExportError(report["error"])
    fixture_list = export_dir / "fixtures.txt"
    fixture_list.write_text("\n".join(fixtures) + "\n", encoding="utf-8")

    results_dir = export_dir / "det_validation"
    pred_path = results_dir / "pred.txt"
    inf = _run_tool(
        settings,
        "infer_det.py",
        [
            f"Global.pretrained_model={ckpt}",
            f"Global.infer_img={fixture_list}",
            f"Global.save_res_path={pred_path}",
        ],
        config_path,
        export_dir / "infer.log",
        INFER_TIMEOUT_S,
    )
    report["infer_step"] = {"rc": inf["rc"], "seconds": inf["seconds"]}
    if inf["rc"] != 0:
        report["status"] = "failed"
        report["error"] = f"infer_det.py exit code {inf['rc']} (see infer.log)"
        _persist(run_dir, report)
        raise ExportError(report["error"])
    if not pred_path.is_file():
        report["status"] = "failed"
        report["error"] = "inference produced no result file"
        _persist(run_dir, report)
        raise ExportError(report["error"])

    # ---- 4. parse predictions; polygons are in ORIGINAL image coordinates
    predictions = _parse_pred_txt(pred_path)
    fixture_reports = []
    problems = []
    for f in fixtures:
        boxes = predictions.get(f)
        if boxes is None:
            # infer_det keys results by the exact path it was given
            matches = [k for k in predictions if Path(k).name == Path(f).name]
            boxes = predictions[matches[0]] if matches else None
        if boxes is None:
            problems.append(f"no prediction entry for {f}")
            fixture_reports.append({"path": f, "ok": False,
                                    "error": "missing prediction"})
            continue
        img = cv2.imread(f)
        if img is None:
            problems.append(f"fixture unreadable: {f}")
            fixture_reports.append({"path": f, "ok": False,
                                    "error": "unreadable fixture"})
            continue
        h, w = img.shape[:2]
        polys = []
        for b in boxes:
            pts = b.get("points") or []
            clean = []
            ok_pts = True
            for p in pts:
                try:
                    x, y = float(p[0]), float(p[1])
                except (TypeError, ValueError, IndexError):
                    ok_pts = False
                    break
                if not (-COORD_TOLERANCE_PX <= x <= w + COORD_TOLERANCE_PX
                        and -COORD_TOLERANCE_PX <= y <= h + COORD_TOLERANCE_PX):
                    ok_pts = False
                    break
                clean.append([round(x, 1), round(y, 1)])
            if ok_pts and len(clean) >= 3:
                polys.append(clean)
            elif pts:
                problems.append(f"{Path(f).name}: polygon out of bounds/malformed")
        fixture_reports.append(
            {
                "path": f,
                "ok": True,
                "image_size_wh": [w, h],
                "n_boxes_predicted": len(boxes),
                "n_polygons_valid": len(polys),
                "polygons": polys,
            }
        )
    report["fixtures"] = fixture_reports

    overlays = results_dir / "det_results"
    report["overlay_dir"] = str(overlays) if overlays.is_dir() else ""

    # ---- 5. TEST-ONLY marking for smoke runs
    if run.test_only:
        (export_dir / "TEST_ONLY.txt").write_text(
            "TEST-ONLY ARTIFACTS\n"
            "Produced from a synthetic smoke run (kind=smoke, test_only=True).\n"
            "Never a production model candidate.\n",
            encoding="utf-8",
        )

    if problems:
        report["status"] = "failed"
        report["error"] = "; ".join(problems[:10])
        _persist(run_dir, report)
        raise ExportError(report["error"])

    report["status"] = "ok"
    report["n_fixtures"] = len(fixture_reports)
    report["n_polygons_total"] = sum(
        f.get("n_polygons_valid", 0) for f in fixture_reports
    )
    _persist(run_dir, report)
    return report


def _persist(run_dir: Path, report: dict) -> None:
    try:
        (run_dir / "export" / "export_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except OSError:
        pass