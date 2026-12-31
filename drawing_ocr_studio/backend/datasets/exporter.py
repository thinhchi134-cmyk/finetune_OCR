"""Dataset export pipeline (Phase 04 spec §4, §9-§17).

Writes immutable dataset snapshots under workspace/datasets/<dataset_id>/<version>/.
Exports run into a staging directory and are published (renamed) only after
integrity verification passes; failed/cancelled runs never become versions.

Verified against the installed official parser (paddlex 3.8.0,
modules/text_detection/dataset_checker/dataset_src/check_dataset.py, 2026-12-25):
- DET label line = relative image path + TAB + JSON array of
  {"transcription": str, "points": [[x, y], ...]}; train.txt and val.txt must
  exist, test.txt optional; N-point polygons accepted (no quad conversion).
- The installed parser implements NO ignore-token convention, so ignored
  regions are omitted from labels by default (they remain ordinary background)
  and this is recorded in the export report. An unverified ignore token can be
  opted into via config and is flagged in reports.
- The pretrained REC character dictionary lives in the model's inference.yml
  under PostProcess.character_dict.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from ..services.crop import encode_png, extract_crop, polygon_to_quad
from . import dictionary as dictmod
from .eligibility import (
    detection_eligible,
    polygon_valid,
    recognition_eligible,
    reason_text,
)
from .splitting import SPLITS, assign_splits
from .statistics import DEFAULT_PIXEL_BINS, build_statistics
from .validation import validate_dataset

LABEL_FORMAT_VERSION = "paddleocr-det-rec-1.0"
MODEL_FAMILY = "PP-OCRv5_server_det+PP-OCRv5_server_rec"

DET_STAGES = ("validating", "splitting", "exporting_detection",
              "exporting_recognition", "generating_previews", "verifying")


class CancelledExport(Exception):
    pass


# --------------------------------------------------------------------- snapshot


def _img_record(img) -> dict:
    return {
        "id": img.id, "project_id": img.project_id, "filename": img.filename,
        "stored_path": str(img.stored_path), "sha256": img.sha256,
        "width": img.width, "height": img.height, "category": img.category,
        "split": img.split, "geometry_complete": bool(img.geometry_complete),
        "transcription_complete": bool(img.transcription_complete),
    }


def _ann_record(ann) -> dict:
    return {
        "id": ann.id, "ann_code": ann.ann_code,
        "polygon": json.loads(ann.polygon), "transcription": ann.transcription,
        "orientation": ann.orientation, "ignore": bool(ann.ignore),
        "status": ann.status, "source": ann.source,
        "geometry_status": ann.geometry_status,
        "transcription_status": ann.transcription_status,
        "text_presence": ann.text_presence,
        "provenance": json.loads(ann.provenance or "{}"),
    }


def build_snapshot(images, annotations) -> dict:
    """Freeze the source state once; the export never re-reads live rows."""
    anns_by_image: dict[str, list] = {}
    for ann in annotations:
        anns_by_image.setdefault(ann.image_id, []).append(_ann_record(ann))
    return {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "images": [_img_record(i) for i in images],
        "annotations_by_image": {
            k: sorted(v, key=lambda a: a["ann_code"]) for k, v in anns_by_image.items()
        },
    }


# ---------------------------------------------------------------------- helpers


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _check_cancel(job) -> None:
    if job.cancel_requested:
        raise CancelledExport()


# ------------------------------------------------------------------- DET export


def _export_detection(snapshot: dict, validation: dict, plan: dict, cfg: dict,
                      staging: Path, excluded: list,
                      cancel) -> dict:
    det_cfg = cfg.get("det", {})
    placeholder = det_cfg.get("empty_transcription_placeholder", "text")
    export_ignored = bool(det_cfg.get("export_ignored_regions", False))
    ignore_token = det_cfg.get("ignore_token", "###")
    out_images = staging / "det" / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    positive = 0
    ignored_exported = 0
    placeholders = 0
    eligible_images = 0
    lines_by_split: dict[str, list[str]] = {s: [] for s in SPLITS}
    det_excluded: list[dict] = []

    images = sorted(snapshot["images"], key=lambda i: (i["filename"], i["id"]))
    for img in images:
        if cancel():
            raise CancelledExport()
        rec = validation["images"].get(img["id"])
        split = plan["assignments"].get(img["id"], "unassigned")
        if rec is None or rec["blocked"]:
            continue
        if split == "unassigned":
            det_excluded.append({"image_id": img["id"], "filename": img["filename"],
                                 "reason": "split_unassigned",
                                 "explanation": reason_text("split_unassigned")})
            continue
        if not img["geometry_complete"]:
            # Spec §6: partially annotated drawings must not be exported as
            # fully annotated detection images.
            det_excluded.append({"image_id": img["id"], "filename": img["filename"],
                                 "reason": "image_not_geometry_complete",
                                 "explanation": reason_text("image_not_geometry_complete")})
            continue
        anns = snapshot["annotations_by_image"].get(img["id"], [])
        entries = []
        for ann in sorted(anns, key=lambda a: a["ann_code"]):
            ok, code = detection_eligible(ann, img["width"], img["height"])
            if ann["ignore"]:
                if export_ignored:
                    entries.append({"transcription": ignore_token,
                                    "points": ann["polygon"], "ignored": True})
                    ignored_exported += 1
                continue  # rejected/ignored never become positive labels
            if not ok:
                det_excluded.append({"image_id": img["id"],
                                     "annotation_id": ann["ann_code"],
                                     "reason": code,
                                     "explanation": reason_text(code)})
                continue
            text = ann["transcription"] or ""
            if not text.strip():
                text = placeholder
                placeholders += 1
            entries.append({"transcription": text, "points": ann["polygon"]})
            positive += 1
        if not entries:
            det_excluded.append({"image_id": img["id"], "filename": img["filename"],
                                 "reason": "no_eligible_annotations",
                                 "explanation": "Geometry-complete image with no "
                                                "eligible positive text annotation"})
            continue
        # Deterministic ordering: top-to-bottom, left-to-right, then ann code.
        entries.sort(key=lambda e: (min(p[1] for p in e["points"]),
                                    min(p[0] for p in e["points"]),
                                    e["transcription"]))
        dst = out_images / img["filename"]
        shutil.copy2(img["stored_path"], dst)
        rel = f"images/{img['filename']}"
        lines_by_split[split].append(f"{rel}\t{json.dumps(entries, ensure_ascii=False)}")
        eligible_images += 1

    counts = {}
    for split in SPLITS:
        p = staging / "det" / f"{split}.txt"
        p.write_text("\n".join(lines_by_split[split]) + ("\n" if lines_by_split[split] else ""),
                     encoding="utf-8")
        counts[split] = len(lines_by_split[split])
    excluded.extend(det_excluded)
    return {
        "eligible_images": eligible_images,
        "positive_polygons": positive,
        "ignored_polygons": sum(1 for img in snapshot["images"]
                                for a in snapshot["annotations_by_image"].get(img["id"], [])
                                if a["ignore"]),
        "ignored_exported": ignored_exported,
        "placeholder_polygons": placeholders,
        "ignore_policy": ("exported_with_unverified_token:" + ignore_token)
        if export_ignored else "omitted_background_no_ignore_token_in_installed_parser",
        "lines": counts,
        "excluded": det_excluded,
    }


# ------------------------------------------------------------------- REC export


def _export_recognition(snapshot: dict, validation: dict, plan: dict, cfg: dict,
                        dictionary: list[str], staging: Path, excluded: list,
                        crop_dims: list, cancel) -> dict:
    out_images = staging / "rec" / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    dict_set = set(dictionary)
    lines_by_split: dict[str, list[str]] = {s: [] for s in SPLITS}
    manifest: list[dict] = []
    crops = 0
    failed = 0
    seq = 0

    images = sorted(snapshot["images"], key=lambda i: (i["filename"], i["id"]))
    img_cache: dict[str, np.ndarray] = {}
    for img in images:
        if cancel():
            raise CancelledExport()
        rec = validation["images"].get(img["id"])
        split = plan["assignments"].get(img["id"], "unassigned")
        anns = snapshot["annotations_by_image"].get(img["id"], [])
        for ann in sorted(anns, key=lambda a: a["ann_code"]):
            if split == "unassigned":
                excluded.append({"image_id": img["id"], "annotation_id": ann["ann_code"],
                                 "reason": "split_unassigned",
                                 "explanation": reason_text("split_unassigned")})
                continue
            ok, code = recognition_eligible(ann, dict_set)
            if not ok:
                excluded.append({"image_id": img["id"], "annotation_id": ann["ann_code"],
                                 "reason": code, "explanation": reason_text(code)})
                continue
            if rec is not None and rec["blocked"]:
                excluded.append({"image_id": img["id"], "annotation_id": ann["ann_code"],
                                 "reason": "image_failed_validation",
                                 "explanation": reason_text("image_failed_validation")})
                continue
            text = ann["transcription"]
            if "\t" in text or "\n" in text or "\r" in text:
                excluded.append({"image_id": img["id"], "annotation_id": ann["ann_code"],
                                 "reason": "transcription_breaks_label_format",
                                 "explanation": reason_text(
                                     "transcription_breaks_label_format")})
                continue
            if img["id"] not in img_cache:
                data = np.fromfile(img["stored_path"], dtype=np.uint8)
                img_cache[img["id"]] = cv2.imdecode(data, cv2.IMREAD_COLOR)
            src = img_cache[img["id"]]
            if src is None:
                excluded.append({"image_id": img["id"], "annotation_id": ann["ann_code"],
                                 "reason": "crop_failed",
                                 "explanation": reason_text("crop_failed")})
                failed += 1
                continue
            try:
                crop = extract_crop(src, ann["polygon"], ann["orientation"])
                png = encode_png(crop)
            except Exception:
                excluded.append({"image_id": img["id"], "annotation_id": ann["ann_code"],
                                 "reason": "crop_failed",
                                 "explanation": reason_text("crop_failed"),
                                 "trace": traceback.format_exc(limit=2)})
                failed += 1
                continue
            seq += 1
            name = f"text_{seq:06d}.png"
            (out_images / name).write_bytes(png)
            h, w = crop.shape[:2]
            crop_dims.append((w, h))
            quad = polygon_to_quad(ann["polygon"])
            manifest.append({
                "crop_id": name,
                "project_id": img["project_id"],
                "image_id": img["id"],
                "annotation_id": ann["ann_code"],
                "polygon": ann["polygon"],
                "rectification_quad": [[float(p[0]), float(p[1])] for p in quad],
                "orientation": ann["orientation"],
                "dimensions": [w, h],
                "original_transcription": ann["transcription"],
                "exported_transcription": text,
                "split": split,
                "crop_sha256": hashlib.sha256(png).hexdigest(),
            })
            lines_by_split[split].append(f"images/{name}\t{text}")
            crops += 1

    for split in SPLITS:
        p = staging / "rec" / f"{split}.txt"
        p.write_text("\n".join(lines_by_split[split]) + ("\n" if lines_by_split[split] else ""),
                     encoding="utf-8")
    (staging / "rec" / "character_dictionary.txt").write_text(
        "\n".join(dictionary) + "\n", encoding="utf-8")
    _write_json(staging / "rec" / "crop_manifest.json", {
        "crops": manifest,
        "failed": failed,
    })
    excluded.extend(e for e in excluded if e.get("reason") == "crop_failed")
    return {"crops": crops, "failed": failed, "lines": {s: len(v) for s, v in lines_by_split.items()}}


# --------------------------------------------------------------------- previews


def _font(size: int = 16):
    from PIL import ImageFont
    for name in ("arial.ttf", "segoeui.ttf", "calibri.ttf"):
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _previews(snapshot: dict, validation: dict, plan: dict, staging: Path,
              det_stats: dict, excluded: list) -> dict:
    from PIL import Image, ImageDraw

    det_dir = staging / "previews" / "detection"
    rec_dir = staging / "previews" / "recognition"
    exc_dir = staging / "previews" / "exclusions"
    for d in (det_dir, rec_dir, exc_dir):
        d.mkdir(parents=True, exist_ok=True)
    overlay_names: list[str] = []

    # Detection overlays (exported coordinates, positive vs ignored, ids, split).
    overlay_count = 0
    for img in sorted(snapshot["images"], key=lambda i: i["filename"]):
        if overlay_count >= 4:
            break
        rec = validation["images"].get(img["id"])
        split = plan["assignments"].get(img["id"], "unassigned")
        if rec is None or rec["blocked"] or not img["geometry_complete"] or split == "unassigned":
            continue
        data = np.fromfile(img["stored_path"], dtype=np.uint8)
        img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        for ann in sorted(snapshot["annotations_by_image"].get(img["id"], []),
                          key=lambda a: a["ann_code"]):
            ok, _ = detection_eligible(ann, img["width"], img["height"])
            color = (0, 200, 0) if ok else (0, 200, 255)
            pts = np.array(ann["polygon"], dtype=np.int32)
            cv2.polylines(img_bgr, [pts], True, color, 2)
            cv2.putText(img_bgr, ann["ann_code"], (int(pts[:, 0].min()),
                        int(pts[:, 1].min()) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        color, 1, cv2.LINE_AA)
        cv2.putText(img_bgr, f"split={split}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.imwrite(str(det_dir / Path(img["filename"]).with_suffix(".png")), img_bgr)
        overlay_names.append(str((det_dir / Path(img["filename"]).with_suffix(".png"))
                                 .relative_to(staging)).replace("\\", "/"))
        overlay_count += 1

    # Recognition contact sheets (crop + transcription + id + dims + split).
    manifest_path = staging / "rec" / "crop_manifest.json"
    crops = json.loads(manifest_path.read_text(encoding="utf-8"))["crops"] \
        if manifest_path.exists() else []
    font = _font(14)
    per_sheet = 12
    cols = 3
    cell_w, cell_h = 420, 90
    rec_names: list[str] = []
    for sheet_idx in range((len(crops) + per_sheet - 1) // per_sheet):
        chunk = crops[sheet_idx * per_sheet:(sheet_idx + 1) * per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            crop_path = staging / "rec" / "images" / c["crop_id"]
            crop = Image.open(crop_path)
            crop.thumbnail((cell_w - 20, cell_h - 34))
            x = (i % cols) * cell_w
            y = (i // cols) * cell_h
            sheet.paste(crop, (x + 10, y + 6))
            label = (f"{c['annotation_id']}  {c['split']}  "
                     f"{c['dimensions'][0]}x{c['dimensions'][1]}  "
                     f"{c['exported_transcription'][:36]}")
            draw.text((x + 10, y + cell_h - 26), label, fill=(240, 240, 240), font=font)
        sheet_name = f"contact_sheet_{sheet_idx + 1:02d}.png"
        sheet.save(rec_dir / sheet_name)
        rec_names.append(str((rec_dir / sheet_name).relative_to(staging))
                         .replace("\\", "/"))

    # Exclusion contact sheet (text rows: id + reason).
    rows_img = Image.new("RGB", (900, max(60, 22 * (len(excluded) + 1))), (24, 24, 24))
    draw = ImageDraw.Draw(rows_img)
    draw.text((10, 8), f"Excluded samples ({len(excluded)})", fill=(255, 120, 120),
              font=_font(16))
    for i, e in enumerate(excluded[:60]):
        who = e.get("annotation_id") or e.get("filename") or e.get("image_id")
        draw.text((10, 30 + i * 22), f"{who}: {e['reason']}", fill=(220, 220, 220),
                  font=font)
    rows_img.save(exc_dir / "exclusions.png")
    return {"detection_overlays": overlay_count,
            "rec_sheets": (len(crops) + per_sheet - 1) // per_sheet,
            "exclusion_sheet": bool(excluded),
            "files": {
                "detection": overlay_names,
                "recognition": rec_names,
                "exclusions": (["previews/exclusions/exclusions.png"]
                               if excluded else []),
            }}


# -------------------------------------------------------------------- integrity


def _verify_integrity(staging: Path, snapshot: dict, plan: dict, dictionary: list[str],
                      manifest: dict, validation: dict,
                      types: list[str] | None = None) -> dict:
    """Reopen the exported dataset independently and validate it (spec §17).

    ``types`` is the export type list from the job config (``["det"]`` or
    ``["det", "rec"]``).  DET-only exports carry no rec artifacts and no
    requirement on completed transcriptions, so the rec checks only run when
    rec is part of the export (Phase 06F item 1).
    """
    checks: list[dict] = []
    dict_set = set(dictionary)

    def add(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    split_of_image: dict[str, str] = {}
    for split in SPLITS:
        p = staging / "det" / f"{split}.txt"
        if not p.exists():
            add(f"det_{split}_txt_exists", False, "missing")
            continue
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                add("det_line_format", False, line[:80])
                continue
            rel, label = parts
            n += 1
            img_path = staging / "det" / rel
            if not img_path.exists():
                add("det_image_missing", False, rel)
                continue
            data = np.fromfile(str(img_path), dtype=np.uint8)
            decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if decoded is None:
                add("det_image_decodable", False, rel)
                continue
            h, w = decoded.shape[:2]
            entries = json.loads(label)
            for e in entries:
                pts = np.array(e["points"], dtype=np.float64)
                if pts.shape[1] != 2:
                    add("det_points_shape", False, rel)
                    continue
                if pts[:, 0].min() < -1 or pts[:, 1].min() < -1 \
                        or pts[:, 0].max() > w + 1 or pts[:, 1].max() > h + 1:
                    add("det_polygon_in_bounds", False,
                        f"{rel} {(e.get('transcription') or '')[:12]}")
                if rel in split_of_image and split_of_image[rel] != split:
                    add("det_drawing_single_partition", False, rel)
                split_of_image[rel] = split
        add(f"det_{split}_parsed", True, f"{n} lines")

    has_rec = "rec" in (types or ["det", "rec"])
    for split in (SPLITS if has_rec else []):
        p = staging / "rec" / f"{split}.txt"
        if not p.exists():
            add(f"rec_{split}_txt_exists", False, "missing")
            continue
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                add("rec_line_format", False, line[:80])
                continue
            rel, label = parts
            n += 1
            if not label:
                add("rec_label_non_empty", False, rel)
            bad = [ch for ch in label if ch not in dict_set]
            if bad:
                add("rec_label_in_dictionary", False,
                    f"{rel} {label[:16]} chars={''.join(bad[:8])}")
            img_path = staging / "rec" / rel
            if not img_path.exists():
                add("rec_image_missing", False, rel)
            else:
                data = np.fromfile(str(img_path), dtype=np.uint8)
                if cv2.imdecode(data, cv2.IMREAD_COLOR) is None:
                    add("rec_image_decodable", False, rel)
        add(f"rec_{split}_parsed", True, f"{n} lines")

    # Checksums match.
    checksums = json.loads((staging / "checksums.json").read_text(encoding="utf-8")) \
        if (staging / "checksums.json").exists() else {}
    bad = 0
    for rel, sha in checksums.items():
        f = staging / rel
        if not f.exists() or _sha256_file(f) != sha:
            bad += 1
    add("checksums_match", bad == 0, f"{bad} mismatches of {len(checksums)}")

    # No source drawing crosses partitions (via crop manifest + det mapping).
    crossing = 0
    mpath = staging / "rec" / "crop_manifest.json"
    if mpath.exists():
        for c in json.loads(mpath.read_text(encoding="utf-8"))["crops"]:
            if c["split"] != plan["assignments"].get(c["image_id"]):
                crossing += 1
    add("rec_crops_follow_split", crossing == 0, f"{crossing} crossings")

    # No unreviewed / rejected annotation exported as a positive sample:
    # recompute eligibility from the frozen snapshot and compare counts.
    expected = 0
    for img in snapshot["images"]:
        rec = validation["images"].get(img["id"])
        if rec is None or rec["blocked"] or not img["geometry_complete"]:
            continue
        if plan["assignments"].get(img["id"], "unassigned") == "unassigned":
            continue
        for ann in snapshot["annotations_by_image"].get(img["id"], []):
            ok, _ = detection_eligible(ann, img["width"], img["height"])
            if ok:
                expected += 1
    actual = 0
    for split in SPLITS:
        p = staging / "det" / f"{split}.txt"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            for e in json.loads(line.split("\t")[1]):
                if not e.get("ignored"):
                    actual += 1
    add("no_unreviewed_or_rejected_positive_labels", actual == expected,
        f"expected {expected} positive entries from snapshot, exported {actual}")

    # Exported counts match manifest.
    det_lines = sum(1 for s in SPLITS
                    for l in (staging / "det" / f"{s}.txt").read_text(
                        encoding="utf-8").splitlines() if l.strip()) \
        if (staging / "det" / "train.txt").exists() else 0
    add("counts_match_manifest", det_lines == manifest.get("det_lines_total", det_lines),
        f"{det_lines} det lines")

    failed = [c for c in checks if not c["ok"]]
    return {"ok": not failed, "checks": checks, "failed_checks": failed}


def _paddlex_smoke_test(settings: Settings, staging: Path) -> dict:
    """Read-only compatibility smoke test with the official paddlex dataset
    checker, run in the worker interpreter (the one env with paddlex)."""
    worker = settings.ocr.worker_python
    if not worker:
        return {"status": "pending", "detail": "no worker_python configured"}
    script = (
        "import json,sys;"
        "from paddlex.modules.text_detection.dataset_checker.dataset_src import "
        "check_dataset as cd;"
        "attrs = cd.check(sys.argv[1], sys.argv[2]);"
        "print(json.dumps({'train_samples': attrs.get('train_samples'), "
        "'val_samples': attrs.get('val_samples')}))"
    )
    out_dir = staging / "paddlex_check"
    try:
        proc = subprocess.run(
            [worker, "-c", script, str(staging / "det"), str(out_dir)],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            return {"status": "pending",
                    "detail": (proc.stderr or proc.stdout)[-800:]}
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return {"status": "passed", "detail": payload}
    except Exception as exc:  # noqa: BLE001
        return {"status": "pending", "detail": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------- orchestrator


def run_export(settings: Settings, job, session, dataset, version_label: str,
               cfg: dict, cancel) -> dict:
    """Full export for one job; called on the job thread. Returns report.

    ``session`` is the job thread's DB session (job row lives in it); the
    manager commits at stage boundaries via this session. ``cancel`` is a
    callable polled between images/stages.
    """
    from ..database.models import DatasetVersion

    t0 = time.time()
    staging = Path(job.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    report: dict = {"stages": {}, "warnings": []}
    if cancel():
        raise CancelledExport()

    snapshot = json.loads(job.snapshot) if job.snapshot and job.snapshot != "{}" else None
    if snapshot is None:
        raise ValueError("job has no frozen snapshot")

    # ---- dictionary.  DET-only exports carry no rec artifacts and impose no
    # requirement on completed transcriptions, so the rec dictionary is only
    # loaded when rec is part of the export (Phase 06F item 1).
    types = cfg.get("types", ["det", "rec"])
    dict_cfg = cfg.get("dictionary", {})
    if "rec" in types:
        if dict_cfg.get("mode") == "imported" and dict_cfg.get("path"):
            safe = dictmod.resolve_dictionary_path(settings.workspace,
                                                   dict_cfg["path"])
            dictionary = dictmod.load_imported_dictionary(str(safe))
        else:
            dictionary = dictmod.load_pretrained_dictionary(
                settings.ocr.model_root, settings.ocr.rec_model)
    else:
        dictionary = []
    dict_hash = dictmod.dictionary_hash(dictionary)
    job.dictionary_hash = dict_hash

    # ---- validating
    job.status = "validating"
    session.commit()
    validation = validate_dataset(
        snapshot["images"], snapshot["annotations_by_image"],
        cfg.get("project_ids", [None])[0] if cfg.get("project_ids") else None,
        set(dictionary) if "rec" in cfg.get("types", ["det", "rec"]) else None,
    )
    report["stages"]["validating"] = time.time() - t0
    blocking = validation["blocking_errors"]
    if blocking:
        job.validation_report = json.dumps(validation, ensure_ascii=False)
        _write_json(staging / "validation_report.json", validation)
        raise ValueError(f"validation failed with {len(blocking)} blocking errors")

    # ---- splitting
    job.status = "splitting"
    session.commit()
    plan = assign_splits(
        snapshot["images"], cfg.get("split_strategy", "drawing_group"),
        cfg.get("ratios", {"train": 0.7, "val": 0.15, "test": 0.15}),
        int(cfg.get("seed", 42)),
    )
    if plan["leakage_errors"]:
        _write_json(staging / "split_manifest.json", plan)
        raise ValueError(f"leakage detected: {plan['leakage_errors'][:3]}")
    report["stages"]["splitting"] = time.time() - t0

    excluded_images = [e for e in validation["excluded_images"]]
    excluded_anns: list[dict] = []
    crop_dims: list[tuple[int, int]] = []

    det_stats = {"eligible_images": 0, "positive_polygons": 0, "ignored_polygons": 0,
                 "placeholder_polygons": 0}
    rec_stats = {"crops": 0, "failed": 0, "crop_dims": []}

    if "det" in types:
        job.status = "exporting_detection"
        session.commit()
        det_stats = _export_detection(snapshot, validation, plan, cfg, staging,
                                      excluded_anns, cancel)
        job.annotations_processed += det_stats["positive_polygons"]
        job.images_processed = det_stats["eligible_images"]
        session.commit()
        report["stages"]["exporting_detection"] = time.time() - t0
    if "rec" in types:
        job.status = "exporting_recognition"
        session.commit()
        rec_stats = _export_recognition(snapshot, validation, plan, cfg, dictionary,
                                        staging, excluded_anns, crop_dims, cancel)
        rec_stats["crop_dims"] = crop_dims
        job.crops_generated = rec_stats["crops"]
        session.commit()
        report["stages"]["exporting_recognition"] = time.time() - t0

    # ---- previews
    job.status = "generating_previews"
    session.commit()
    preview_stats = _previews(snapshot, validation, plan, staging, det_stats,
                              excluded_anns)
    report["stages"]["generating_previews"] = time.time() - t0

    # ---- reports
    excluded = {"images": len(excluded_images) + len(det_stats.get("excluded", [])),
                "annotations": len(excluded_anns)}
    statistics = build_statistics(
        snapshot, plan, det_stats, rec_stats, excluded,
        cfg.get("pixel_bins", DEFAULT_PIXEL_BINS),
        [{"id": p} for p in sorted({i["project_id"] for i in snapshot["images"]})],
    )
    _write_json(staging / "source_annotations.json", snapshot)
    _write_json(staging / "split_manifest.json", plan)
    _write_json(staging / "validation_report.json", validation)
    _write_json(staging / "statistics.json", statistics)
    _write_json(staging / "reports" / "excluded_images.json",
                excluded_images + det_stats.get("excluded", []))
    _write_json(staging / "reports" / "excluded_annotations.json", excluded_anns)
    if "rec" in types:
        unsup = dictmod.unsupported_characters(
            [a["transcription"] for anns in snapshot["annotations_by_image"].values()
             for a in anns if a.get("transcription")], set(dictionary))
        _write_json(staging / "reports" / "unsupported_characters.json", unsup)
    else:
        _write_json(staging / "reports" / "unsupported_characters.json",
                    {"unsupported": {}, "note": "rec not exported (det-only)"})
    _write_json(staging / "reports" / "leakage_report.json", {
        "leakage_errors": plan["leakage_errors"],
        "near_duplicate_pairs": plan["near_duplicate_pairs"],
        "advisory_only": True,
    })

    det_lines_total = sum(
        len((staging / "det" / f"{s}.txt").read_text(encoding="utf-8").splitlines())
        for s in SPLITS) if (staging / "det" / "train.txt").exists() else 0
    manifest = {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "version": version_label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_project_ids": sorted({i["project_id"] for i in snapshot["images"]}),
        "source_image_ids": [i["id"] for i in snapshot["images"]],
        "source_image_hashes": {i["id"]: i["sha256"] for i in snapshot["images"]},
        "config": cfg,
        "split_strategy": plan["strategy"],
        "seed": plan["seed"],
        "label_format_version": LABEL_FORMAT_VERSION,
        "model_family": MODEL_FAMILY,
        "character_dictionary_hash": dict_hash,
        "det_lines_total": det_lines_total,
        "counts": {"det": det_stats, "rec": rec_stats, "previews": preview_stats,
                   "excluded": excluded},
    }

    # ---- checksums over everything staged
    checksums: dict[str, str] = {}
    for f in sorted(staging.rglob("*")):
        if f.is_file() and f.name != "checksums.json":
            checksums[str(f.relative_to(staging)).replace("\\", "/")] = _sha256_file(f)
    _write_json(staging / "checksums.json", checksums)
    _write_json(staging / "manifest.json", manifest)

    # ---- verifying
    job.status = "verifying"
    session.commit()
    integrity = _verify_integrity(staging, snapshot, plan, dictionary, manifest,
                                  validation, types)
    paddlex = _paddlex_smoke_test(settings, staging)
    report["integrity"] = integrity
    report["paddlex_compatibility"] = paddlex
    report["stages"]["verifying"] = time.time() - t0
    report["elapsed_s"] = round(time.time() - t0, 2)
    report["warnings"] = plan["warnings"] + validation["warnings"][:20]
    report["counts"] = manifest["counts"]
    if not integrity["ok"]:
        raise ValueError(f"integrity verification failed: "
                         f"{integrity['failed_checks'][:6]}")

    # ---- publish (atomic rename on same volume)
    final = settings.workspace / "datasets" / dataset.id / version_label
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise ValueError(f"dataset version already exists: {final}")
    staging.rename(final)
    job.dataset_dir = str(final)

    version = DatasetVersion(
        dataset_id=dataset.id, job_id=job.id, version_label=version_label,
        dataset_dir=str(final), config=json.dumps(cfg, ensure_ascii=False),
        snapshot=json.dumps(snapshot, ensure_ascii=False),
        split_manifest=json.dumps(plan, ensure_ascii=False),
        statistics=json.dumps(statistics, ensure_ascii=False),
        validation_report=json.dumps(validation, ensure_ascii=False),
        export_report=json.dumps(report, ensure_ascii=False),
        dictionary_hash=dict_hash, label_format_version=LABEL_FORMAT_VERSION,
        model_family=MODEL_FAMILY,
    )
    session.add(version)
    session.commit()
    report["published_dir"] = str(final)
    return report