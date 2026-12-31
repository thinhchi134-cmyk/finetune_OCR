#!/usr/bin/env python
"""Phase 06B/06C — controlled detection evaluation worker (spec §12-§23).

Runs in the GLOBAL training/inference interpreter (paddle + shapely available),
launched as an isolated subprocess by the Studio evaluation orchestrator.  The
FastAPI backend NEVER imports paddle (spec §12): all paddle/paddleOCR imports
live in this file only.

Usage:
    <global python> scripts/phase06_eval_worker.py --config <run_dir>/eval_config.json

The frozen evaluation config (written by the orchestrator before launch) fully
describes: dataset version + partition, selected models with inference-model
paths, inference configuration (resolution/resize policy/postprocess params/
warm-up), diagnostic thresholds, optional resolution benchmark and sheet
layout.  Nothing is inferred from yml files at runtime; every post-processing
parameter is explicit and traceable (spec §5).

Pipeline per model (spec §12):
    verify artifacts -> initialize runtime -> warm-up -> per-image loop
    (decode original resolution -> reproduce DetResizeForTest + NormalizeImage
    -> inference -> DBPostProcess -> polygons in ORIGINAL coordinates ->
    official DetectionIoUEvaluator matching + pure-Python diagnostic adapter
    with parity check -> diagnostics) -> aggregate -> artifacts.

Artifacts (spec §13, §16, §18-§23), under <run_dir>/models/<model_id>/:
    predictions.jsonl, official_metrics.json, per_image_metrics.json,
    matches.jsonl, error_registry.json, performance.json,
    stratified_metrics.json, overlays/<image>/01..06.png, sheets/*.png
Run-level: <run_dir>/evaluation_report.json, hard_cases.json,
resolution_benchmark/<model_id>/results.{json,csv}, progress.json.

Exit codes: 0 completed, 1 failed, 130 cancelled (CANCEL flag file).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))

from backend.evaluation import matching  # noqa: E402
from backend.evaluation.contracts import model_dir_name  # noqa: E402
from backend.evaluation.evaluator_ref import reference_block  # noqa: E402

# ---------------------------------------------------------------------------
# progress reporting
# ---------------------------------------------------------------------------


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Progress:
    """Atomic progress.json writer polled by the orchestrator (spec §24)."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / "progress.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = {
            "stage": "created", "message": "", "current_model": None,
            "processed": 0, "total": 0, "failed": 0, "updated_utc": now(),
        }

    def set(self, stage: str, message: str = "", current_model: str | None = None,
            processed: int | None = None, total: int | None = None,
            failed: int | None = None) -> None:
        if current_model is not None:
            self.state["current_model"] = current_model
        if processed is not None:
            self.state["processed"] = processed
        if total is not None:
            self.state["total"] = total
        if failed is not None:
            self.state["failed"] = failed
        self.state.update(stage=stage, message=message, updated_utc=now())
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        print(f"[{stage}] {message}", flush=True)


class Cancelled(Exception):
    pass


def check_cancel(run_dir: Path) -> None:
    if (run_dir / "CANCEL").exists():
        raise Cancelled()


# ---------------------------------------------------------------------------
# statistics helpers (spec §20 — never fabricate timing)
# ---------------------------------------------------------------------------


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def timing_stats(values: list[float]) -> dict:
    if not values:
        return {k: None for k in ("mean", "median", "p90", "p95", "max", "count")}
    return {
        "mean": round(statistics.fmean(values), 3),
        "median": round(statistics.median(values), 3),
        "p90": round(pct(values, 0.90), 3),
        "p95": round(pct(values, 0.95), 3),
        "max": round(max(values), 3),
        "count": len(values),
    }


# ---------------------------------------------------------------------------
# preprocessing: exact reproduction of DetResizeForTest (type 0) +
# NormalizeImage + Permute (ppocr/data/imaug/operators.py:208-324)
# ---------------------------------------------------------------------------

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def det_resize_type0(img, limit_side_len: int, limit_type: str,
                     max_side_limit: int = 4000):
    """Reproduces operators.py resize_image_type0 exactly (truncating int()
    then 32-multiple rounding, min side 32)."""
    import cv2  # noqa: PLC0415

    h, w = img.shape[:2]
    if h + w < 64:  # official image_padding branch
        pad = __import__("numpy").zeros((max(32, h), max(32, w), 3), "uint8")
        pad[:h, :w, :] = img
        img = pad
        h, w = img.shape[:2]
    if limit_type == "max":
        ratio = float(limit_side_len) / max(h, w) if max(h, w) > limit_side_len else 1.0
    elif limit_type == "min":
        ratio = float(limit_side_len) / min(h, w) if min(h, w) < limit_side_len else 1.0
    elif limit_type == "resize_long":
        ratio = float(limit_side_len) / max(h, w)
    else:
        raise ValueError(f"unsupported limit_type: {limit_type}")
    resize_h, resize_w = int(h * ratio), int(w * ratio)
    if max(resize_h, resize_w) > max_side_limit:
        ratio = float(max_side_limit) / max(resize_h, resize_w)
        resize_h, resize_w = int(resize_h * ratio), int(resize_w * ratio)
    resize_h = max(int(round(resize_h / 32) * 32), 32)
    resize_w = max(int(round(resize_w / 32) * 32), 32)
    img = cv2.resize(img, (resize_w, resize_h))
    return img, resize_h / float(h), resize_w / float(w), (resize_h, resize_w)


def native_resize(img):
    """Resolution 'native': no scaling; pad to a multiple of 32 with zeros."""
    import numpy as np  # noqa: PLC0415

    h, w = img.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    if ph or pw:
        padded = np.zeros((h + ph, w + pw, 3), dtype=img.dtype)
        padded[:h, :w, :] = img
        img = padded
    return img, 1.0, 1.0, (img.shape[0], img.shape[1]), (ph, pw)


def normalize_image(img_bgr):
    """ppocr NormalizeImage: /255, subtract mean, divide by std (per channel
    in array order), then Permute to CHW float32."""
    import numpy as np  # noqa: PLC0415

    img = img_bgr.astype("float32") / 255.0
    mean = np.array(NORM_MEAN, dtype="float32")
    std = np.array(NORM_STD, dtype="float32")
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))


# ---------------------------------------------------------------------------
# inference runtime (paddle.inference only; checkpoint prep is the
# orchestrator's job — the worker only consumes inference models)
# ---------------------------------------------------------------------------


class Detector:
    def __init__(self, model: dict, inference_cfg: dict):
        import paddle  # noqa: PLC0415
        import paddle.inference as paddle_infer  # noqa: PLC0415

        self.paddle = paddle
        model_file = Path(model["inference_dir"]) / model.get("model_file", "inference.json")
        params_file = Path(model["inference_dir"]) / model.get("params_file", "inference.pdiparams")
        if not model_file.is_file() or not params_file.is_file():
            raise FileNotFoundError(
                f"inference model incomplete for {model['model_id']}: "
                f"{model_file} / {params_file} (run prepare-export first)")
        self.init_started = time.perf_counter()
        cfg = paddle_infer.Config(str(model_file), str(params_file))
        self.use_gpu = bool(inference_cfg.get("use_gpu", True))
        self.device_id = int(inference_cfg.get("device_id", 0))
        if self.use_gpu:
            cfg.enable_use_gpu(512, self.device_id)
        else:
            cfg.disable_gpu()
        cfg.disable_glog_info()
        self.predictor = paddle_infer.create_predictor(cfg)
        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()
        self.place = (paddle.CUDAPlace(self.device_id) if self.use_gpu
                      else paddle.CPUPlace())
        self.init_ms = (time.perf_counter() - self.init_started) * 1000.0

    def gpu_memory_mb(self):
        """Process-level device memory via paddle (method recorded)."""
        try:
            alloc = self.paddle.device.cuda.max_memory_allocated(self.device_id)
            return round(alloc / (1024 * 1024), 1)
        except Exception:  # noqa: BLE001
            return None

    def run(self, arr_chw):
        import numpy as np  # noqa: PLC0415

        # model input is NCHW (batch dimension required by the Conv ops)
        batched = np.asarray(arr_chw)[None, ...]
        t = self.paddle.to_tensor(batched, dtype="float32", place=self.place)
        # paddle 3.x low-level API: run() takes a LIST of tensors in
        # get_input_names() order and returns a LIST of output tensors
        outs = self.predictor.run([t])
        try:
            self.paddle.device.synchronize()  # GPU sync before stopping clock
        except Exception:  # noqa: BLE001
            pass
        if isinstance(outs, dict):
            out = outs[self.output_names[0]]
        else:
            idx = self.output_names.index("maps") if "maps" in self.output_names else 0
            out = outs[idx]
        try:
            return out.numpy()
        except AttributeError:
            return np.asarray(out)


# ---------------------------------------------------------------------------
# overlays (spec §21) and contact sheets (spec §22)
# ---------------------------------------------------------------------------

COLOR_TP = (60, 200, 60)        # green  (BGR)
COLOR_FP = (60, 60, 230)        # red
COLOR_FN = (0, 140, 255)        # orange
COLOR_DIAG = (200, 60, 200)     # purple
COLOR_IGNORE = (150, 150, 150)  # gray
COLOR_GT = (255, 180, 60)       # blue-ish for plain GT overlay
COLOR_PRED = (255, 120, 40)     # cyan-ish for plain prediction overlay

LEGEND = [
    ("TP (matched)", COLOR_TP), ("FP (false positive)", COLOR_FP),
    ("FN (false negative)", COLOR_FN), ("diagnostic (split/merge/dup/loc)", COLOR_DIAG),
    ("ignored region", COLOR_IGNORE),
]


def _line_thickness(size_wh):
    return max(2, round(max(size_wh) / 700))


def _draw_polys(img, polys, color, thickness, dashed=False):
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    for poly in polys:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        if dashed:
            # dashed approximation: draw short segments along the perimeter
            flat = np.array(poly, dtype=np.float64)
            n = len(flat)
            for i in range(n):
                a, b = flat[i], flat[(i + 1) % n]
                seg_len = float(np.linalg.norm(b - a))
                if seg_len < 1:
                    continue
                steps = max(1, int(seg_len // 12))
                for s in range(steps):
                    if s % 2 == 0:
                        continue
                    p1 = a + (b - a) * (s / steps)
                    p2 = a + (b - a) * ((s + 1) / steps)
                    cv2.line(img, tuple(np.int32(p1)), tuple(np.int32(p2)),
                             color, thickness)
        else:
            cv2.polylines(img, [pts], True, color, thickness)


def _legend(img, title=""):
    import cv2  # noqa: PLC0415

    h, w = img.shape[:2]
    th = max(2, round(max(h, w) / 700))
    box_w, box_h = 340, 30 + 22 * len(LEGEND)
    cv2.rectangle(img, (8, 8), (8 + box_w, 8 + box_h), (255, 255, 255), -1)
    cv2.rectangle(img, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), 1)
    y = 26
    if title:
        cv2.putText(img, title, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 1, cv2.LINE_AA)
        y += 22
    for label, color in LEGEND:
        cv2.rectangle(img, (16, y - 9), (40, y + 3), color, -1)
        cv2.putText(img, label, (48, y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        y += 22


def _save_png(path: Path, img):
    import cv2  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def make_overlays(out_dir: Path, stem: str, img, gt_items, pred_items,
                  repro: dict, diag_records: list, model_id: str):
    """Writes 01..06 overlay PNGs on copies of the ORIGINAL image (spec §21).
    Original images are never modified."""
    import cv2  # noqa: PLC0415

    th = _line_thickness(img.shape[:2])
    gt_polys = [g["points"] for g in gt_items]
    pred_polys = [p["points"] for p in pred_items]
    ignore_gt = [gt_polys[i] for i in repro.get("gt_ignore_indices", [])]
    care_gt = [gt_polys[i] for i in range(len(gt_polys))
               if i not in repro.get("gt_ignore_indices", [])
               and i not in repro.get("invalid_gt_indices", [])]
    pairs = repro.get("pairs", [])
    matched_gt = {gi for gi, _ in pairs}
    matched_pred = {pi for _, pi in pairs}
    fn_gt = [gt_polys[i] for i in range(len(gt_polys))
             if i not in matched_gt
             and i not in repro.get("gt_ignore_indices", [])
             and i not in repro.get("invalid_gt_indices", [])]
    fp_pred = [pred_polys[i] for i in range(len(pred_polys))
               if i not in matched_pred and i not in repro.get("dontcare_pred_indices", [])
               and i not in repro.get("invalid_pred_indices", [])]
    tp_pred = [pred_polys[pi] for _, pi in pairs]
    diag_pred, diag_gt = [], []
    for rec in diag_records:
        cats = set(rec.get("categories", [])) - {"ignored_region"}
        if not cats:
            continue
        if rec.get("side") == "pred":
            diag_pred.append(pred_polys[rec["index"]])
        else:
            diag_gt.append(gt_polys[rec["index"]])

    base = img.copy()
    # 01 ground truth
    o = base.copy()
    _draw_polys(o, care_gt, COLOR_GT, th)
    _draw_polys(o, ignore_gt, COLOR_IGNORE, th, dashed=True)
    _save_png(out_dir / stem / "01_ground_truth.png", o)
    # 02 predictions
    o = base.copy()
    _draw_polys(o, pred_polys, COLOR_PRED, th)
    _save_png(out_dir / stem / "02_predictions.png", o)
    # 03 evaluation overlay (TP/FP/FN/ignore + legend)
    o = base.copy()
    _draw_polys(o, ignore_gt, COLOR_IGNORE, th, dashed=True)
    _draw_polys(o, care_gt, COLOR_FN, th)          # FN = unmatched GT (orange)
    _draw_polys(o, tp_pred, COLOR_TP, th)          # TP green
    _draw_polys(o, fp_pred, COLOR_FP, th)          # FP red
    _legend(o, f"{model_id} :: {stem}")
    _save_png(out_dir / stem / "03_evaluation_overlay.png", o)
    # 04 false positives
    o = base.copy()
    _draw_polys(o, ignore_gt, COLOR_IGNORE, th, dashed=True)
    _draw_polys(o, fp_pred, COLOR_FP, th)
    _save_png(out_dir / stem / "04_false_positives.png", o)
    # 05 false negatives
    o = base.copy()
    _draw_polys(o, fn_gt, COLOR_FN, th)
    _save_png(out_dir / stem / "05_false_negatives.png", o)
    # 06 geometry diagnostics
    o = base.copy()
    _draw_polys(o, diag_pred, COLOR_DIAG, th)
    _draw_polys(o, diag_gt, COLOR_DIAG, th, dashed=True)
    _save_png(out_dir / stem / "06_geometry_errors.png", o)


class ContactSheets:
    """Paginated error contact sheets with context crops (spec §22)."""

    def __init__(self, run_dir: Path, model_id: str, padding: int,
                 cell_w: int, cols: int, per_page: int):
        self.root = run_dir / "models" / model_dir_name(model_id) / "sheets"
        self.padding = padding
        self.cell_w = cell_w
        self.cols = cols
        self.per_page = per_page
        self.items: dict[str, list] = {}

    def add(self, category: str, img, image_id: str, caption: str, bbox):
        self.items.setdefault(category, []).append((img, image_id, caption, bbox))

    def build(self):
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        self.root.mkdir(parents=True, exist_ok=True)
        for category, entries in self.items.items():
            if not entries:
                continue
            pages = math.ceil(len(entries) / self.per_page)
            for page in range(pages):
                chunk = entries[page * self.per_page:(page + 1) * self.per_page]
                cells = []
                for img, image_id, caption, bbox in chunk:
                    h, w = img.shape[:2]
                    x0 = max(0, int(bbox[0]) - self.padding)
                    y0 = max(0, int(bbox[1]) - self.padding)
                    x1 = min(w, int(bbox[2]) + self.padding)
                    y1 = min(h, int(bbox[3]) + self.padding)
                    crop = img[y0:y1, x0:x1]
                    if crop.size == 0:
                        crop = img
                    scale = self.cell_w / max(crop.shape[1], 1)
                    cell = cv2.resize(crop, (self.cell_w,
                                             max(1, int(crop.shape[0] * scale))))
                    cells.append((cell, image_id, caption, (x0, y0, x1, y1)))
                # tile grid
                cell_h = max(c[0].shape[0] for c in cells) + 46
                grid_w = self.cols * (self.cell_w + 8)
                rows = math.ceil(len(cells) / self.cols)
                sheet = np.full((rows * cell_h, grid_w, 3), 255, np.uint8)
                for i, (cell, image_id, caption, box) in enumerate(cells):
                    r, c = divmod(i, self.cols)
                    y, x = r * cell_h, c * (self.cell_w + 8)
                    sheet[y:y + cell.shape[0], x:x + cell.shape[1]] = cell
                    cv2.putText(sheet, f"{image_id} box={box}", (x, y + cell.shape[0] + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.putText(sheet, caption, (x, y + cell.shape[0] + 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 160), 1, cv2.LINE_AA)
                _save_png(self.root / f"{category}_p{page + 1}.png", sheet)


# ---------------------------------------------------------------------------
# stratified metrics (spec §18)
# ---------------------------------------------------------------------------

RESOLUTION_BINS = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 10 ** 9)]


def _bin_index(value, bins):
    for i, b in enumerate(bins):
        if value < b:
            return i
    return len(bins)


def _bin_label(i, bins):
    if i == 0:
        return f"below {bins[0]}px"
    if i == len(bins):
        return f"{bins[-1]}px and above"
    return f"{bins[i - 1]} to below {bins[i]}px"


def stratified_metrics(label_rows, images_meta, per_image, text_size_bins):
    """per_image: list of dicts with gt_items, pred_items, repro, timing, dims."""
    out: dict = {"note": "diagnostic strata; sample counts always shown; "
                         "unknown metadata remains unknown (spec §18)"}
    # --- text size (GT oriented height; effective size after preprocessing)
    ts_bins = {"note": "GT oriented polygon height in ORIGINAL pixels; "
                       "diagnostic bins, not readability thresholds",
               "bins": [ _bin_label(i, text_size_bins)
                         for i in range(len(text_size_bins) + 1)],
               "groups": []}
    agg = {i: {"gt": 0, "matched": 0, "effective_height_sum": 0.0}
           for i in range(len(text_size_bins) + 1)}
    for meta in images_meta:
        ratio = meta["ratio_h"]
        for rec in per_image:
            if rec["image_id"] != meta["image_id"]:
                continue
            pairs = rec["repro"].get("pairs", [])
            matched_gt = {gi for gi, _ in pairs}
            for gi, g in enumerate(rec["gt_items"]):
                if g.get("ignore"):
                    continue
                h = matching.oriented_height(g["points"]) or 0.0
                b = _bin_index(h, text_size_bins)
                agg[b]["gt"] += 1
                agg[b]["effective_height_sum"] += h * ratio
                if gi in matched_gt:
                    agg[b]["matched"] += 1
    for i in range(len(text_size_bins) + 1):
        a = agg[i]
        recall = (a["matched"] / a["gt"]) if a["gt"] else None
        ts_bins["groups"].append({
            "bin": ts_bins["bins"][i], "gt_count": a["gt"],
            "matched": a["matched"], "missed": a["gt"] - a["matched"],
            "recall": round(recall, 6) if recall is not None else None,
            "mean_effective_text_size_after_preprocessing":
                round(a["effective_height_sum"] / a["gt"], 2) if a["gt"] else None,
        })
    out["text_size"] = ts_bins

    # --- image resolution (image-level: all predictions belong to the image)
    res = {"note": "image long-side bins; image-level precision/recall/hmean",
           "groups": []}
    ragg = {i: {"images": 0, "gt": 0, "pred": 0, "matched": 0,
                "e2e_sum": 0.0} for i in range(len(RESOLUTION_BINS))}
    for meta, rec in zip(images_meta, per_image):
        long_side = max(meta["width"], meta["height"])
        b = _bin_index(long_side, [b[1] for b in RESOLUTION_BINS])
        g = ragg[b]
        g["images"] += 1
        g["gt"] += rec["repro"]["gt_care"]
        g["pred"] += rec["repro"]["det_care"]
        g["matched"] += rec["repro"]["det_matched"]
        g["e2e_sum"] += rec["timing_ms"]["total"] or 0.0
    for i, (lo, hi) in enumerate(RESOLUTION_BINS):
        g = ragg[i]
        precision = g["matched"] / g["pred"] if g["pred"] else 0.0
        recall = g["matched"] / g["gt"] if g["gt"] else 0.0
        hmean = (2 * precision * recall / (precision + recall)
                 if precision + recall else 0.0)
        res["groups"].append({
            "bin": f"{lo} to below {hi}" if hi < 10 ** 8 else f"{lo} and above",
            "image_count": g["images"], "gt_care": g["gt"], "det_care": g["pred"],
            "det_matched": g["matched"],
            "precision": round(precision, 6), "recall": round(recall, 6),
            "hmean": round(hmean, 6),
            "mean_e2e_ms": round(g["e2e_sum"] / g["images"], 2) if g["images"] else None,
        })
    out["resolution"] = res

    # --- orientation (estimated geometric orientation only)
    ori = {"note": "ESTIMATED geometric orientation from GT polygon principal "
                   "angle; does not establish reading direction (spec §18)",
           "groups": []}
    buckets = {"horizontal (|angle| < 22.5deg)": [0, 0],
               "vertical (67.5deg - 112.5deg)": [0, 0],
               "other": [0, 0]}
    for rec in per_image:
        pairs = rec["repro"].get("pairs", [])
        matched_gt = {gi for gi, _ in pairs}
        for gi, g in enumerate(rec["gt_items"]):
            if g.get("ignore"):
                continue
            ang = matching.principal_angle_deg(g["points"])
            a = min(abs(ang), 180 - abs(ang))
            if a < 22.5:
                key = "horizontal (|angle| < 22.5deg)"
            elif 67.5 <= a <= 112.5:
                key = "vertical (67.5deg - 112.5deg)"
            else:
                key = "other"
            buckets[key][0] += 1
            if gi in matched_gt:
                buckets[key][1] += 1
    for key, (n, m) in buckets.items():
        ori["groups"].append({"orientation": key, "gt_count": n, "matched": m,
                              "missed": n - m,
                              "recall": round(m / n, 6) if n else None})
    out["orientation"] = ori

    # --- drawing category (only if the dataset snapshot annotates it)
    cat = {"note": "drawing category from dataset snapshot when available; "
                   "unknown metadata remains unknown (spec §18)", "groups": []}
    by_cat: dict[str, dict] = {}
    for meta, rec in zip(images_meta, per_image):
        c = meta.get("category") or "unknown"
        g = by_cat.setdefault(c, {"images": 0, "gt": 0, "pred": 0, "matched": 0})
        g["images"] += 1
        g["gt"] += rec["repro"]["gt_care"]
        g["pred"] += rec["repro"]["det_care"]
        g["matched"] += rec["repro"]["det_matched"]
    for c, g in sorted(by_cat.items()):
        precision = g["matched"] / g["pred"] if g["pred"] else 0.0
        recall = g["matched"] / g["gt"] if g["gt"] else 0.0
        hmean = (2 * precision * recall / (precision + recall)
                 if precision + recall else 0.0)
        cat["groups"].append({"category": c, "image_count": g["images"],
                              "gt_care": g["gt"], "det_care": g["pred"],
                              "precision": round(precision, 6),
                              "recall": round(recall, 6), "hmean": round(hmean, 6)})
    out["drawing_category"] = cat
    return out


# ---------------------------------------------------------------------------
# main evaluation
# ---------------------------------------------------------------------------


def load_snapshot_categories(version_dir: Path) -> dict:
    """Best-effort image -> category map from the frozen dataset snapshot."""
    for name in ("snapshot.json", "source_annotations.json"):
        p = version_dir / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        out: dict[str, str] = {}

        def walk(node):
            if isinstance(node, dict):
                img = node.get("image") or node.get("filename") or node.get("path")
                c = node.get("category")
                if img and c:
                    out[Path(str(img)).name] = str(c)
                for v in node.values():
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(data)
        if out:
            return out
    return {}


def evaluate_model(model: dict, cfg: dict, label_rows: list, run_dir: Path,
                   progress: Progress, sheets: ContactSheets) -> dict:
    """Full spec §12 pipeline for one model. Returns the run-level summary."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from ppocr.metrics.eval_det_iou import DetectionIoUEvaluator  # noqa: PLC0415
    from ppocr.postprocess.db_postprocess import DBPostProcess  # noqa: PLC0415

    model_id = model["model_id"]
    inf = cfg["inference"]
    version_dir = Path(cfg["dataset"]["version_dir"])
    images_dir = Path(cfg["dataset"]["images_dir"])
    model_dir = run_dir / "models" / model_dir_name(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = model_dir / "overlays"

    post_kwargs = {
        "thresh": float(inf["thresh"]),
        "box_thresh": float(inf["box_thresh"]),
        "unclip_ratio": float(inf["unclip_ratio"]),
        "max_candidates": 1000,
        "use_dilation": False,
        "score_mode": "fast",
        "box_type": inf["box_type"],
    }
    post = DBPostProcess(**post_kwargs)
    evaluator = DetectionIoUEvaluator()

    progress.set("initializing", f"model {model_id}: creating predictor", model_id)
    detector = Detector(model, inf)
    gpu_baseline = detector.gpu_memory_mb()

    resolution = inf["resolution"]
    resize_policy = inf["resize_policy"]

    def preprocess(img):
        if resolution == "native":
            img2, rh, rw, dims, pad = native_resize(img)
        else:
            img2, rh, rw, dims = det_resize_type0(
                img, int(resolution), resize_policy,
                int(inf.get("max_side_limit", 4000)))
            pad = (0, 0)
        arr = normalize_image(img2)
        return arr, rh, rw, dims, pad

    # ---- warm-up (excluded from steady-state statistics, spec §20)
    warm_images = [r for r in label_rows
                   if (images_dir / r["image"].split("/")[-1]).is_file()][:1]
    warm_n = int(inf.get("warmup", 0))
    if warm_n > 0 and warm_images:
        progress.set("warming_up", f"model {model_id}: {warm_n} warm-up pass(es)",
                     model_id)
        img = cv2.imread(str(images_dir / warm_images[0]["image"].split("/")[-1]))
        arr, rh, rw, dims, _ = preprocess(img)
        shape_list = [[img.shape[0], img.shape[1], rh, rw]]
        for _ in range(warm_n):
            maps = detector.run(arr)
            post({"maps": maps}, shape_list)

    # ---- evaluation loop
    total = len(label_rows)
    progress.set("evaluating", f"model {model_id}: 0/{total}", model_id,
                 processed=0, total=total, failed=0)
    predictions: list[dict] = []
    official_results: list[dict] = []
    per_image: list[dict] = []
    matches: list[dict] = []
    errors: list[dict] = []
    timings = {"decode": [], "preprocess": [], "inference": [],
               "postprocess": [], "total": []}
    failed_images = 0
    parity_mismatches = []
    pred_counter = 0
    images_meta: list[dict] = []
    snapshot_cats = load_snapshot_categories(version_dir)

    repeats = max(1, int(cfg.get("repeats", 1)))
    for rep in range(repeats):
        for row in label_rows:
            check_cancel(run_dir)
            rel = row["image"].split("/")[-1]
            img_path = images_dir / rel
            stem = Path(rel).stem
            image_id = Path(rel).name
            t_total0 = time.perf_counter()
            try:
                if not img_path.is_file():
                    raise FileNotFoundError(f"image not found: {img_path}")
                care = [p for p in row["polygons"] if not p.get("ignore")]
                if not care:
                    raise ValueError("no ground truth in partition (spec §8 blocks "
                                     "standard accuracy evaluation)")
                t0 = time.perf_counter()
                img = cv2.imread(str(img_path))
                if img is None:
                    raise IOError(f"cv2.imread failed: {img_path}")
                t_decode = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                arr, rh, rw, dims, pad = preprocess(img)
                t_pre = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                maps = detector.run(arr)
                t_inf = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                shape_list = [[img.shape[0], img.shape[1], rh, rw]]
                boxes = post({"maps": maps}, shape_list)[0]["points"]
                t_post = (time.perf_counter() - t0) * 1000.0

                t_total = (time.perf_counter() - t_total0) * 1000.0

                pred_items, pred_ids = [], []
                for box in boxes:
                    pred_counter += 1
                    pred_ids.append(f"pred-{pred_counter:06d}")
                    pred_items.append({
                        "points": [[int(round(float(x))), int(round(float(y)))]
                                   for x, y in np.asarray(box).reshape(-1, 2)],
                    })
                gt_items = [{"points": p["points"], "ignore": bool(p.get("ignore"))}
                            for p in row["polygons"]]

                # official evaluator (primary metrics, spec §11/§14)
                off = evaluator.evaluate_image(gt_items, pred_items)
                official_results.append(off)

                # diagnostic adapter + parity verification (spec §11/§16)
                repro = matching.official_reproduce(gt_items, pred_items)
                if not (off["gtCare"] == repro["gt_care"]
                        and off["detCare"] == repro["det_care"]
                        and off["detMatched"] == repro["det_matched"]):
                    parity_mismatches.append({
                        "image_id": image_id,
                        "official": dict(off),
                        "adapter": {"gt_care": repro["gt_care"],
                                    "det_care": repro["det_care"],
                                    "det_matched": repro["det_matched"]},
                    })

                diag = matching.classify_diagnostics(
                    gt_items, pred_items, repro, cfg.get("diag_thresholds") or None)

                # pair-level geometry evidence -> matches.jsonl
                gt_polys = [g["points"] for g in gt_items]
                pred_polys = [p["points"] for p in pred_items]
                for gi, pi in repro["pairs"]:
                    g, p = gt_polys[gi], pred_polys[pi]
                    inter = matching.intersection_area(g, p)
                    matches.append({
                        "image_id": image_id, "model_id": model_id,
                        "gt_index": gi, "pred_index": pi,
                        "iou": round(matching.iou(g, p), 6),
                        "intersection_area": round(inter, 3),
                        "inter_over_gt": round(matching.inter_over_gt(g, p), 6),
                        "inter_over_pred": round(matching.inter_over_pred(g, p), 6),
                        "centroid_distance": round(
                            matching.centroid_distance(g, p), 3),
                        "gt_oriented_height": round(
                            matching.oriented_height(g), 3),
                        "orientation_difference_deg": round(
                            matching.angle_difference(
                                matching.principal_angle_deg(g),
                                matching.principal_angle_deg(p)), 3),
                    })

                # Error registry (Phase 06F item 5): ONE record per official
                # TP/FP/FN/ignore/invalid item so the explorer can reach every
                # official record, with adapter geometry diagnostics layered on
                # top (official counts themselves untouched).
                matched_gt = {gi for gi, _ in repro["pairs"]}
                matched_pred = {pi for _, pi in repro["pairs"]}
                invalid_gt = set(repro.get("invalid_gt_indices", []))
                invalid_pred = set(repro.get("invalid_pred_indices", []))
                dontcare_pred = set(repro.get("dontcare_pred_indices", []))
                gt_ignore = set(repro.get("gt_ignore_indices", []))
                diag_by = {(r["side"], r["index"]): r for r in diag}
                for gi in range(len(gt_items)):
                    if gi in invalid_gt:
                        status = "invalid"
                    elif gi in gt_ignore:
                        status = "ignore"
                    elif gi in matched_gt:
                        status = "tp"
                    else:
                        status = "fn"
                    d = diag_by.get(("gt", gi)) or {}
                    errors.append({
                        "error_id": f"{model_id}:{stem}:gt{gi}",
                        "image_id": image_id, "model_id": model_id,
                        "side": "gt", "index": gi, "status": status,
                        "categories": d.get("categories", []),
                        "evidence": d.get("evidence", {}),
                        "polygon": gt_polys[gi],
                        "review_status": "pending",
                        "review_labels": None,
                    })
                for pi in range(len(pred_items)):
                    if pi in invalid_pred:
                        status = "invalid"
                    elif pi in dontcare_pred:
                        status = "ignore"
                    elif pi in matched_pred:
                        status = "tp"
                    else:
                        status = "fp"
                    d = diag_by.get(("pred", pi)) or {}
                    errors.append({
                        "error_id": f"{model_id}:{stem}:pred{pi}",
                        "image_id": image_id, "model_id": model_id,
                        "side": "pred", "index": pi, "status": status,
                        "categories": d.get("categories", []),
                        "evidence": d.get("evidence", {}),
                        "polygon": pred_polys[pi],
                        "review_status": "pending",
                        "review_labels": None,
                    })

                if rep == 0:  # predictions persisted from the first pass only
                    pred_records = []
                    for pi, p in enumerate(pred_items):
                        pred_records.append({
                            "prediction_id": pred_ids[pi],
                            "polygon": p["points"],
                            "detection_score": None,  # v3.8.0 DBPostProcess emits none
                        })
                    predictions.append({
                        "image_id": image_id, "model_id": model_id,
                        "image_width": img.shape[1], "image_height": img.shape[0],
                        "coordinate_space": "original_image",
                        "status": "completed",
                        "predictions": pred_records,
                        "timing_ms": {
                            "decoding": round(t_decode, 3),
                            "preprocessing": round(t_pre, 3),
                            "inference": round(t_inf, 3),
                            "postprocessing": round(t_post, 3),
                            "total": round(t_total, 3),
                        },
                    })
                    per_image.append({
                        "image_id": image_id, "gt_items": gt_items,
                        "pred_items": pred_items, "repro": repro,
                        "official": dict(off),
                        "timing_ms": {"decode": t_decode, "preprocess": t_pre,
                                      "inference": t_inf, "postprocess": t_post,
                                      "total": t_total},
                    })
                    images_meta.append({
                        "image_id": image_id, "width": img.shape[1],
                        "height": img.shape[0], "ratio_h": rh, "ratio_w": rw,
                        "input_dims": list(dims), "pad": list(pad),
                        "category": snapshot_cats.get(rel),
                    })
                    # visual artifacts (spec §21/§22) — first pass only
                    make_overlays(overlays_dir, stem, img, gt_items, pred_items,
                                  repro, diag, model_id)
                    pairs_set = {(gi, pi) for gi, pi in repro["pairs"]}
                    matched_gt = {gi for gi, _ in pairs_set}
                    matched_pred = {pi for _, pi in pairs_set}
                    gt_polys_l = [g["points"] for g in gt_items]
                    pred_polys_l = [p["points"] for p in pred_items]

                    def bbox_of(polys):
                        xs = [x for poly in polys for x, y in poly]
                        ys = [y for poly in polys for x, y in poly]
                        return (min(xs), min(ys), max(xs), max(ys))

                    for pi in range(len(pred_polys_l)):
                        if pi in matched_pred or pi in repro.get("dontcare_pred_indices", []):
                            continue
                        if pi in repro.get("invalid_pred_indices", []):
                            sheets.add("invalid_prediction", img, image_id,
                                       f"{model_id} pred#{pi} INVALID",
                                       bbox_of([pred_polys_l[pi]]))
                            continue
                        # spec §22: false positives always get a sheet; the
                        # diagnostic sheets below are an ADDITIONAL layer
                        sheets.add("false_positive", img, image_id,
                                   f"{model_id} pred#{pi} FP",
                                   bbox_of([pred_polys_l[pi]]))
                        cats = [e["categories"] for e in errors
                                if e["side"] == "pred" and e["index"] == pi
                                and e["image_id"] == image_id]
                        flat = sorted({c for cl in cats for c in cl})
                        for c in flat:
                            if c in ("partial_detection", "duplicate_detection",
                                     "split_detection", "merged_detection",
                                     "localization_error", "uncertain"):
                                ev = next((e["evidence"] for e in errors
                                           if e["side"] == "pred" and e["index"] == pi
                                           and c in e["categories"]), {})
                                sheets.add(c, img, image_id,
                                           f"{model_id} pred#{pi} {c} "
                                           f"iou={ev.get('iou', '-')}",
                                           bbox_of([pred_polys_l[pi]]))
                    for gi in range(len(gt_polys_l)):
                        if gi in matched_gt or gi in repro.get("gt_ignore_indices", []):
                            continue
                        if gi in repro.get("invalid_gt_indices", []):
                            continue
                        sheets.add("false_negative", img, image_id,
                                   f"{model_id} gt#{gi} FN",
                                   bbox_of([gt_polys_l[gi]]))
                    for rec in errors:
                        if rec["image_id"] != image_id or rec["side"] != "gt":
                            continue
                        cats = rec["categories"]
                        if "split_detection" in cats:
                            sheets.add("split_detection", img, image_id,
                                       f"{model_id} gt#{rec['index']} SPLIT",
                                       bbox_of([gt_polys_l[rec["index"]]]))

                if rep == 0:
                    timings["decode"].append(t_decode)
                    timings["preprocess"].append(t_pre)
                    timings["inference"].append(t_inf)
                    timings["postprocess"].append(t_post)
                    timings["total"].append(t_total)
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001 - record, never omit (spec §13)
                failed_images += 1
                if rep == 0:
                    predictions.append({
                        "image_id": image_id, "model_id": model_id,
                        "coordinate_space": "original_image",
                        "status": "failed",
                        "error": f"{type(e).__name__}: {e}",
                        "predictions": [], "timing_ms": {
                            "decoding": None, "preprocessing": None,
                            "inference": None, "postprocessing": None,
                            "total": None},
                    })
                    per_image.append(None)  # keep alignment for meta
                    images_meta.append({"image_id": image_id, "width": 0,
                                        "height": 0, "ratio_h": 1.0, "ratio_w": 1.0,
                                        "input_dims": None, "pad": None,
                                        "category": snapshot_cats.get(rel)})
                print(f"  [failed] {image_id}: {type(e).__name__}: {e}", flush=True)
            progress.set("evaluating",
                         f"model {model_id}: {len(predictions)}/{total}",
                         model_id, processed=len(predictions), total=total,
                         failed=failed_images)

    # ---- aggregate (official micro-average is authoritative, spec §14)
    official_agg = evaluator.combine_results(official_results)
    adapter_agg = matching.aggregate_official(
        [p["repro"] for p in per_image if p])
    gpu_peak = detector.gpu_memory_mb()

    n_eval = len(official_results)
    complete = failed_images == 0 and not parity_mismatches
    warnings = []
    if failed_images:
        warnings.append(
            f"{failed_images} image(s) failed inference; comparison is INCOMPLETE "
            "unless a documented common-subset diagnostic evaluation is performed")
    if parity_mismatches:
        warnings.append(
            f"{len(parity_mismatches)} per-image parity mismatch(es) between "
            "official evaluator and diagnostic adapter")
    if model.get("test_only"):
        warnings.append("model is TEST-ONLY (synthetic smoke artifact); "
                        "never a production candidate (spec §7)")

    # ---- write model artifacts
    official_metrics = {
        "model_id": model_id,
        "official_aggregate": {
            "precision": official_agg["precision"],
            "recall": official_agg["recall"],
            "hmean": official_agg["hmean"],
            "tp": sum(r["detMatched"] for r in official_results),
            "fp": (sum(r["detCare"] for r in official_results)
                   - sum(r["detMatched"] for r in official_results)),
            "fn": (sum(r["gtCare"] for r in official_results)
                   - sum(r["detMatched"] for r in official_results)),
        },
        "counts": {
            "evaluated_images": n_eval,
            "failed_images": failed_images,
            "eligible_gt": sum(r["gtCare"] for r in official_results),
            "ignored_gt": sum(1 for row in label_rows for p in row["polygons"]
                              if p.get("ignore")),
            "predictions": sum(len(p["predictions"]) for p in predictions),
            "ignored_predictions": sum(
                len(r.get("dontcare_pred_indices", []))
                for r in (p["repro"] for p in per_image if p)),
        },
        "matching_threshold": {"iou_constraint": matching.OFFICIAL_IOU_CONSTRAINT,
                               "area_precision_constraint":
                                   matching.OFFICIAL_AREA_PRECISION_CONSTRAINT,
                               "criterion": "strict IoU > iou_constraint"},
        "evaluator": reference_block(Path(cfg["repo"])),
        "adapter_aggregate_diagnostic_only": adapter_agg,
        "parity": {"images_checked": n_eval,
                   "mismatches": parity_mismatches,
                   "ok": not parity_mismatches},
        "complete": complete,
        "warnings": warnings,
        "postprocess_params": post_kwargs,
        "inference": {k: inf[k] for k in
                      ("resolution", "resize_policy", "box_type", "thresh",
                       "box_thresh", "unclip_ratio", "warmup", "use_gpu")
                      if k in inf},
        "computed_utc": now(),
    }
    (model_dir / "official_metrics.json").write_text(
        json.dumps(official_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (model_dir / "per_image_metrics.json").write_text(json.dumps(
        [{"image_id": p["image_id"], "official": p["official"],
          "adapter": {"gt_care": p["repro"]["gt_care"],
                      "det_care": p["repro"]["det_care"],
                      "det_matched": p["repro"]["det_matched"],
                      "metrics": p["repro"]["metrics"]}}
         for p in per_image if p], indent=2), encoding="utf-8")
    with (model_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in predictions:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (model_dir / "matches.jsonl").open("w", encoding="utf-8") as f:
        for rec in matches:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (model_dir / "error_registry.json").write_text(
        json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")

    progress.set("analyzing", f"model {model_id}: stratified metrics", model_id)
    valid_meta = [m for m, p in zip(images_meta, per_image) if p]
    valid_recs = [p for p in per_image if p]
    strat = stratified_metrics(label_rows, valid_meta, valid_recs,
                               cfg.get("text_size_bins") or [8, 16, 32, 64])
    (model_dir / "stratified_metrics.json").write_text(
        json.dumps(strat, indent=2, ensure_ascii=False), encoding="utf-8")

    progress.set("generating_artifacts", f"model {model_id}: contact sheets + "
                                          "performance", model_id)
    sheets.build()

    import paddle  # noqa: PLC0415
    runtime = {
        "python": sys.version.split()[0],
        "paddle": paddle.__version__,
        "numpy": np.__version__,
        "cv2": cv2.__version__,
        "evaluator": reference_block(Path(cfg["repo"])),
    }
    n = len(timings["total"])
    performance = {
        "model_id": model_id,
        "init_ms": round(detector.init_ms, 2),
        "warmup_count": warm_n,
        "warmup_excluded_from_statistics": True,
        "repeats": repeats,
        "images": n,
        "failed_images": failed_images,
        "decode_ms": timing_stats(timings["decode"]),
        "preprocess_ms": timing_stats(timings["preprocess"]),
        "inference_ms": timing_stats(timings["inference"]),
        "postprocess_ms": timing_stats(timings["postprocess"]),
        "total_ms": timing_stats(timings["total"]),
        "images_per_second": round(n / (sum(timings["total"]) / 1000.0), 4)
        if n and sum(timings["total"]) > 0 else None,
        "gpu": {
            "memory_method": "paddle.device.cuda.max_memory_allocated "
                             "(process-level, device-wide measured separately)",
            "baseline_mb": gpu_baseline,
            "peak_mb": gpu_peak,
            "device": f"cuda:{detector.device_id}" if detector.use_gpu else "cpu",
        },
        "timing_method": "wall-clock around synchronous paddle.inference "
                         "Predictor.run + paddle.device.synchronize",
        "runtime": runtime,
    }
    (model_dir / "performance.json").write_text(
        json.dumps(performance, indent=2), encoding="utf-8")

    del detector  # free GPU before next model (spec §12: sequential models)
    gt_counts: dict[str, int] = {}
    for meta, p in zip(images_meta, per_image):
        if p:
            gt_counts[meta["image_id"]] = sum(
                1 for g in p["gt_items"] if not g.get("ignore"))
    return {
        "model_id": model_id,
        "name": model.get("name"),
        "kind": model.get("kind"),
        "test_only": bool(model.get("test_only")),
        "provenance": model.get("provenance", {}),
        "official": official_metrics["official_aggregate"],
        "counts": official_metrics["counts"],
        "complete": complete,
        "warnings": warnings,
        "performance": {"init_ms": performance["init_ms"],
                        "total_ms": performance["total_ms"],
                        "images_per_second": performance["images_per_second"],
                        "gpu_peak_mb": gpu_peak},
        "per_image_repro": [p["repro"] for p in per_image if p],
        "images_meta": valid_meta,
        "gt_counts": gt_counts,
        "error_registry_size": len(errors),
    }


# ---------------------------------------------------------------------------
# resolution benchmark (spec §19) — one model + resolution at a time
# ---------------------------------------------------------------------------


def resolution_benchmark(model: dict, cfg: dict, label_rows: list,
                         run_dir: Path, progress: Progress) -> dict:
    from ppocr.metrics.eval_det_iou import DetectionIoUEvaluator  # noqa: PLC0415
    from ppocr.postprocess.db_postprocess import DBPostProcess  # noqa: PLC0415
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    model_id = model["model_id"]
    base_inf = dict(cfg["inference"])
    candidates = (cfg.get("resolution_benchmark") or {}).get("candidates") or []
    out_dir = run_dir / "resolution_benchmark" / model_dir_name(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cand in candidates:
        check_cancel(run_dir)
        inf = dict(base_inf)
        inf["resolution"] = cand
        entry: dict = {"resolution": cand, "skipped": False, "reason": None}
        detector = None
        try:
            progress.set("evaluating", f"resolution benchmark {model_id}: {cand}",
                         model_id)
            post = DBPostProcess(thresh=float(inf["thresh"]),
                                 box_thresh=float(inf["box_thresh"]),
                                 unclip_ratio=float(inf["unclip_ratio"]),
                                 max_candidates=1000, use_dilation=False,
                                 score_mode="fast", box_type=inf["box_type"])
            evaluator = DetectionIoUEvaluator()
            detector = Detector(model, inf)
            small_gt, small_matched = 0, 0
            fp = fn = 0
            gt_total = det_total = matched_total = 0
            official_results = []
            inf_times, e2e_times = [], []
            failed = 0
            dims_seen, scales = set(), []
            for row in label_rows:
                rel = row["image"].split("/")[-1]
                img_path = Path(cfg["dataset"]["images_dir"]) / rel
                if not img_path.is_file():
                    failed += 1
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    failed += 1
                    continue
                if inf["resolution"] == "native":
                    img2, rh, rw, dims, pad = native_resize(img)
                else:
                    img2, rh, rw, dims = det_resize_type0(
                        img, int(inf["resolution"]), inf["resize_policy"],
                        int(inf.get("max_side_limit", 4000)))
                    pad = (0, 0)
                arr = normalize_image(img2)
                shape_list = [[img.shape[0], img.shape[1], rh, rw]]
                t0 = time.perf_counter()
                maps = detector.run(arr)
                t1 = time.perf_counter()
                boxes = post({"maps": maps}, shape_list)[0]["points"]
                t2 = time.perf_counter()
                inf_times.append((t1 - t0) * 1000)
                e2e_times.append((t2 - t0) * 1000)
                dims_seen.add(tuple(dims))
                scales.append(rh)
                pred_items = [
                    {"points": [[int(round(float(x))), int(round(float(y)))]
                                for x, y in np.asarray(b).reshape(-1, 2)]}
                    for b in boxes]
                gt_items = [{"points": p["points"], "ignore": bool(p.get("ignore"))}
                            for p in row["polygons"]]
                off = evaluator.evaluate_image(gt_items, pred_items)
                official_results.append(off)
                fp += off["detCare"] - off["detMatched"]
                fn += off["gtCare"] - off["detMatched"]
                repro = matching.official_reproduce(gt_items, pred_items)
                matched_gt = {gi for gi, _ in repro["pairs"]}
                for gi, g in enumerate(gt_items):
                    if g.get("ignore"):
                        continue
                    if (matching.oriented_height(g["points"]) or 99) < 16:
                        small_gt += 1
                        if gi in matched_gt:
                            small_matched += 1
            agg = evaluator.combine_results(official_results)
            # Phase 06F item 7: every row states the requested resolution, the
            # resize policy, the ACTUAL tensor dimensions fed to the predictor
            # and the effective resize scale, so a row can never be read as
            # "resolution X was evaluated at X".
            entry.update({
                "requested_resolution": cand,
                "resize_policy": inf["resize_policy"],
                "max_side_limit": int(inf.get("max_side_limit", 4000)),
                "precision": agg["precision"], "recall": agg["recall"],
                "hmean": agg["hmean"],
                "failed_images": failed,
                "small_text_recall": round(small_matched / small_gt, 6)
                if small_gt else None,
                "small_text_gt": small_gt,
                "false_positives": fp, "false_negatives": fn,
                "inference_latency_ms_mean": round(statistics.fmean(inf_times), 2)
                if inf_times else None,
                "e2e_latency_ms_mean": round(statistics.fmean(e2e_times), 2)
                if e2e_times else None,
                "tensor_dims_seen": [list(d) for d in sorted(dims_seen)],
                "input_dims_seen": [list(d) for d in sorted(dims_seen)],
                "effective_resize_scale_mean": round(statistics.fmean(scales), 4)
                if scales else None,
                "peak_gpu_mb": detector.gpu_memory_mb(),
            })
        except Exception as e:  # noqa: BLE001 - explicit skip reason, no silent
            # downscale (spec §19)
            entry.update({"skipped": True,
                          "reason": f"{type(e).__name__}: {e}"})
        finally:
            if detector is not None:
                del detector
        rows.append(entry)
    result = {"model_id": model_id, "policy": "one model + one resolution at a "
                                              "time; detections never merged",
              "results": rows, "generated_utc": now()}
    (out_dir / "results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    # CSV mirror
    import csv  # noqa: PLC0415

    fields = ["resolution", "requested_resolution", "resize_policy",
              "tensor_dims_seen", "effective_resize_scale_mean",
              "skipped", "reason", "small_text_recall",
              "false_positives", "false_negatives",
              "inference_latency_ms_mean", "e2e_latency_ms_mean",
              "peak_gpu_mb", "failed_images"]
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return result


# ---------------------------------------------------------------------------
# run-level comparison (spec §15) + hard-case queue (spec §23)
# ---------------------------------------------------------------------------


def build_comparison(summaries: list[dict], cfg: dict, run_dir: Path) -> dict:
    baseline_id = cfg.get("baseline_model_id")
    by_id = {s["model_id"]: s for s in summaries}
    baseline = by_id.get(baseline_id)
    comparison = []
    for s in summaries:
        if s["model_id"] == baseline_id or baseline is None:
            continue
        b = baseline
        d = {
            "candidate": s["model_id"], "baseline": baseline_id,
            "delta_precision_pp": round(
                (s["official"]["precision"] - b["official"]["precision"]) * 100, 4),
            "delta_recall_pp": round(
                (s["official"]["recall"] - b["official"]["recall"]) * 100, 4),
            "delta_hmean_pp": round(
                (s["official"]["hmean"] - b["official"]["hmean"]) * 100, 4),
            "delta_precision_rel_pct": None, "delta_recall_rel_pct": None,
            "delta_fp": s["official"]["fp"] - b["official"]["fp"],
            "delta_fn": s["official"]["fn"] - b["official"]["fn"],
            "delta_e2e_latency_ms": round(
                (s["performance"]["total_ms"]["mean"] or 0)
                - (b["performance"]["total_ms"]["mean"] or 0), 3),
            "delta_peak_gpu_mb": round(
                (s["performance"]["gpu_peak_mb"] or 0)
                - (b["performance"]["gpu_peak_mb"] or 0), 1),
            "evaluated_images": {"candidate": s["counts"]["evaluated_images"],
                                 "baseline": b["counts"]["evaluated_images"]},
            "config_differences": {},
        }
        for key in ("precision", "recall", "hmean"):
            bv = b["official"][key]
            d[f"delta_{key}_rel_pct"] = (
                round((s["official"][key] - bv) / bv * 100, 4) if bv else None)
        # paired outcomes per ground-truth instance (GT ids align across models
        # because both models evaluate the same labels file; correspondence via
        # each model's own official pairs — spec §15)
        def matched_by_image(summary):
            out = {}
            for meta, repro in zip(summary["images_meta"],
                                   summary["per_image_repro"]):
                out[meta["image_id"]] = {gi for gi, _ in repro["pairs"]}
            return out

        b_by_img = matched_by_image(b)
        c_by_img = matched_by_image(s)
        paired = {"detected_by_both": 0, "recovered": 0, "regressed": 0,
                  "missed_by_both": 0}
        regression_images: list[str] = []
        recovery_images: list[str] = []
        for image_id in sorted(set(b_by_img) | set(c_by_img)):
            b_set = b_by_img.get(image_id, set())
            c_set = c_by_img.get(image_id, set())
            n_gt = s["gt_counts"].get(image_id,
                                      b["gt_counts"].get(image_id, 0))
            for gi in range(n_gt):
                in_b, in_c = gi in b_set, gi in c_set
                if in_b and in_c:
                    paired["detected_by_both"] += 1
                elif in_c:
                    paired["recovered"] += 1
                    if image_id not in recovery_images:
                        recovery_images.append(image_id)
                elif in_b:
                    paired["regressed"] += 1
                    if image_id not in regression_images:
                        regression_images.append(image_id)
                else:
                    paired["missed_by_both"] += 1
        d["paired_gt_outcomes"] = paired
        d["regression_images"] = regression_images
        d["recovery_images"] = recovery_images
        d["sample_size_note"] = (
            "paired counts are per ground-truth instance; a tiny evaluation "
            "dataset does not support statistical improvement claims (spec §15)")
        # mode B per-model configuration differences
        b_model = next((m for m in cfg["models"]
                        if m["model_id"] == baseline_id), {})
        s_model = next((m for m in cfg["models"]
                        if m["model_id"] == s["model_id"]), {})
        b_conf, s_conf = b_model.get("config") or {}, s_model.get("config") or {}
        d["config_differences"] = {
            k: {"baseline": b_conf.get(k), "candidate": s_conf.get(k)}
            for k in sorted(set(b_conf) | set(s_conf))
            if b_conf.get(k) != s_conf.get(k)
        }
        comparison.append(d)
    return {"baseline_model_id": baseline_id, "comparisons": comparison}


def build_hard_cases(summaries: list[dict], cfg: dict, run_dir: Path,
                     label_rows: list) -> dict:
    """spec §23 — hard-case review queue.

    Human review tool ONLY: never modifies annotations, never converts
    predictions into training labels, never adds evaluation data to the
    training partition.  Provenance (dataset id/version/partition, image
    path, GT polygon) is preserved on every entry.

    Counting / dedup (Phase 06F item 6): one queue slot per (image, GT index)
    for the GT-level priorities 1-3 — a GT missed by every model is NOT
    re-queued by the small-text rule (the small-text flag rides on the
    priority-1 evidence).  Priority 4-6 entries dedup on
    (category, image_id, model_ids).
    """
    by_id = {s["model_id"]: s for s in summaries}
    baseline_id = cfg.get("baseline_model_id")

    def matched_by_image(summary):
        out = {}
        for meta, repro in zip(summary["images_meta"],
                               summary["per_image_repro"]):
            out[meta["image_id"]] = {gi for gi, _ in repro["pairs"]}
        return out

    matched = {s["model_id"]: matched_by_image(s) for s in summaries}
    registries: dict[str, list] = {}
    for s in summaries:
        p = run_dir / "models" / model_dir_name(s["model_id"]) / "error_registry.json"
        registries[s["model_id"]] = (
            json.loads(p.read_text(encoding="utf-8")) if p.is_file() else [])

    gt_meta: dict[str, list] = {}
    for row in label_rows:
        iid = Path(row["image"]).name
        gt_meta[iid] = [
            {"index": i, "points": p["points"], "ignore": bool(p.get("ignore")),
             "oriented_height": round(
                 matching.oriented_height(p["points"]) or 0.0, 2)}
            for i, p in enumerate(row["polygons"])]

    images_dir = Path(cfg["dataset"]["images_dir"])
    provenance = {"dataset_id": cfg["dataset"].get("dataset_id"),
                  "version": cfg["dataset"].get("version"),
                  "partition": cfg["dataset"].get("partition")}

    def entry(priority, category, iid, g=None, model_ids=None, evidence=None):
        return {
            "priority": priority, "category": category,
            "image_id": iid,
            "image_path": str(images_dir / iid),
            "gt_index": g["index"] if g else None,
            "gt_polygon": g["points"] if g else None,
            "gt_oriented_height": g["oriented_height"] if g else None,
            "model_ids": model_ids or [],
            "evidence": evidence or {},
            "provenance": provenance,
            "review_status": "pending",
        }

    cases: list[dict] = []
    # One queue slot per (image, GT index) across the GT-level priorities 1-3:
    # a GT missed by all models must not be re-queued by the small-text rule
    # (Phase 06F item 6 audit — 4 missed GTs previously produced 5 cases).
    seen_gt: set = set()
    seen_case: set = set()

    def add_unique(case: dict) -> None:
        key = (case["category"], case["image_id"], tuple(case["model_ids"]))
        if key not in seen_case:
            seen_case.add(key)
            cases.append(case)

    # priority 1: GT missed by EVERY selected model
    for iid, gts in gt_meta.items():
        for g in gts:
            if g["ignore"]:
                continue
            gi = g["index"]
            missed_by = [mid for mid, m in matched.items()
                         if gi not in m.get(iid, set())]
            if summaries and len(missed_by) == len(summaries):
                seen_gt.add((iid, gi))
                cases.append(entry(1, "missed_by_all_models", iid, g, missed_by,
                                   {"small_text": g["oriented_height"] < 16,
                                    "small_text_threshold_px": 16}))
    # priority 2: regressions vs baseline (matched by baseline, missed by candidate)
    if baseline_id in by_id:
        b_m = matched.get(baseline_id, {})
        for s in summaries:
            if s["model_id"] == baseline_id:
                continue
            c_m = matched.get(s["model_id"], {})
            for iid in sorted(set(b_m) | set(c_m)):
                for g in gt_meta.get(iid, []):
                    if g["ignore"]:
                        continue
                    gi = g["index"]
                    if (iid, gi) in seen_gt:
                        continue
                    if gi in b_m.get(iid, set()) and gi not in c_m.get(iid, set()):
                        seen_gt.add((iid, gi))
                        cases.append(entry(2, "regression_vs_baseline", iid, g,
                                           [s["model_id"]]))
    # priority 3: small-text failures (GT height < 16px, missed by >=1 model)
    for iid, gts in gt_meta.items():
        for g in gts:
            if g["ignore"] or g["oriented_height"] >= 16:
                continue
            gi = g["index"]
            missed_by = [mid for mid, m in matched.items()
                         if gi not in m.get(iid, set())]
            if missed_by and (iid, gi) not in seen_gt:
                seen_gt.add((iid, gi))
                cases.append(entry(3, "small_text_failure", iid, g, missed_by))
    # priority 4: repeated geometric diagnostics within one image
    for s in summaries:
        per_image_diag: dict[str, list] = {}
        for rec in registries[s["model_id"]]:
            cats = set(rec.get("categories", [])) - {"ignored_region"}
            if cats:
                per_image_diag.setdefault(rec["image_id"], []).append(rec)
        for iid, recs in per_image_diag.items():
            if len(recs) >= 2:
                add_unique(entry(
                    4, "repeated_geometric_diagnostics", iid, None,
                    [s["model_id"]],
                    {"count": len(recs),
                     "categories": sorted({c for r in recs
                                            for c in r["categories"]})}))
    # priority 5: split / merge errors
    for s in summaries:
        for rec in registries[s["model_id"]]:
            cats = set(rec.get("categories", []))
            hit = cats & {"split_detection", "merged_detection"}
            if hit:
                add_unique(entry(
                    5, "/".join(sorted(hit)), rec["image_id"], None,
                    [s["model_id"]], rec.get("evidence", {})))
    # priority 6: ambiguous (uncertain) diagnostics
    for s in summaries:
        for rec in registries[s["model_id"]]:
            if "uncertain" in rec.get("categories", []):
                add_unique(entry(
                    6, "uncertain_diagnostic", rec["image_id"], None,
                    [s["model_id"]], rec.get("evidence", {})))

    cases.sort(key=lambda c: (c["priority"], c["image_id"]))
    return {
        "note": "hard-case review queue: human inspection tool only; does NOT "
                "modify annotations, convert predictions to labels, or add "
                "evaluation data to the training partition (spec §23)",
        "generated_utc": now(),
        "total": len(cases),
        "cases": cases,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="frozen eval_config.json path")
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    run_dir = Path(cfg["run_dir"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    progress = Progress(run_dir)

    # repo on sys.path for official components (worker env only)
    repo = Path(cfg["repo"])
    if not (repo / "ppocr" / "metrics" / "eval_det_iou.py").is_file():
        progress.set("failed", f"official evaluator not found under {repo}")
        return 1
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    try:
        import cv2  # noqa: PLC0415,F401
        import numpy as np  # noqa: PLC0415,F401
        import paddle  # noqa: PLC0415,F401
        from ppocr.metrics.eval_det_iou import DetectionIoUEvaluator  # noqa: F401,PLC0415
        from ppocr.postprocess.db_postprocess import DBPostProcess  # noqa: F401,PLC0415
    except Exception as e:  # noqa: BLE001
        progress.set("failed", f"worker environment broken: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 1

    # ---- dataset labels
    from backend.evaluation.eligibility import load_split_labels  # noqa: PLC0415

    version_dir = Path(cfg["dataset"]["version_dir"])
    partition = cfg["dataset"]["partition"]
    label_rows = load_split_labels(version_dir, partition)
    if not label_rows:
        progress.set("failed", "partition has no label rows")
        return 1

    config_hash = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    progress.set("preflight", f"config hash {config_hash[:12]}, "
                              f"{len(label_rows)} images, {len(cfg['models'])} model(s)")

    summaries = []
    try:
        for model in cfg["models"]:
            sheets = ContactSheets(
                run_dir, model["model_id"],
                int(cfg.get("context_padding", 96)),
                int(cfg.get("sheet_cell_width", 320)),
                int(cfg.get("sheet_cols", 4)),
                int(cfg.get("sheet_per_page", 12)))
            summary = evaluate_model(model, cfg, label_rows, run_dir, progress, sheets)
            summaries.append(summary)
            rb = cfg.get("resolution_benchmark") or {}
            if rb.get("enabled"):
                resolution_benchmark(model, cfg, label_rows, run_dir, progress)
    except Cancelled:
        progress.set("cancelled", "cancelled by orchestrator (CANCEL flag)")
        return 130
    except Exception:  # noqa: BLE001
        progress.set("failed", "worker exception (see traceback)")
        traceback.print_exc()
        return 1

    # ---- run-level comparison + report (spec §15, §24)
    progress.set("verifying", "building comparison + hard-case queue")
    comparison = build_comparison(summaries, cfg, run_dir)
    complete = all(s["complete"] for s in summaries)
    report = {
        "run_id": cfg.get("run_id"),
        "config_hash": config_hash,
        "dataset": cfg["dataset"],
        "partition": partition,
        "mode": cfg.get("mode", "A"),
        "baseline_model_id": cfg.get("baseline_model_id"),
        "models": [{k: v for k, v in s.items()
                    if k not in ("per_image_repro", "images_meta")}
                   for s in summaries],
        "comparison": comparison,
        "complete": complete,
        "generated_utc": now(),
        "spec_note": "official DetectionIoUEvaluator metrics are authoritative; "
                     "adapter aggregates are diagnostic-only",
    }
    (run_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # hard-case queue (spec §23) — human review tool, never auto-mutates data
    hard_cases = build_hard_cases(summaries, cfg, run_dir, label_rows)
    (run_dir / "hard_cases.json").write_text(
        json.dumps(hard_cases, indent=2, ensure_ascii=False), encoding="utf-8")

    progress.set("completed", f"report written; complete={complete}")
    print(json.dumps({"verdict": "COMPLETED" if complete else "COMPLETED_WITH_WARNINGS",
                      "models": [s["model_id"] for s in summaries],
                      "complete": complete}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())