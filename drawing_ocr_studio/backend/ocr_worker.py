"""Isolated OCR worker for Drawing OCR Training Studio (Phase 03).

Runs under an explicitly configured interpreter (``ocr.worker_python``) that
has paddlepaddle-gpu; the Studio backend venv itself has NO paddle. The
worker reuses the production ``drawing_ocr`` adapters (detection, Paddle
recognition, Tesseract recognition) imported from the configured
``pipeline_root``; the production pipeline is never modified.

Protocol (JSON lines on stdin/stdout; stdout is EXCLUSIVELY protocol):

Backend -> worker::

    {"cmd": "run", "job": {...job config...}}
    {"cmd": "recognize_one", "job": {...single-polygon config...}}
    {"cmd": "cancel", "job_id": "..."}
    {"cmd": "shutdown"}

Worker -> backend::

    {"type": "ready", "pid": ..., "python": "..."}
    {"type": "progress", "job_id": ..., "stage": "...", "detail": ...}
    {"type": "result", "job_id": ..., "status": "completed|cancelled|failed",
     "error": "", "summary": {...}, "artifacts": {...}}
    {"type": "cancel_ack", "job_id": ..., "cancelled_active": bool}
    {"type": "error", "error": "..."}

Rules honored (Phase 03 spec):
* models are named explicitly (PP-OCRv5_server_det / PP-OCRv5_server_rec);
  the cache directory must contain them, otherwise the job FAILS loudly —
  no downloads, no substitution with other models (e.g. PP-OCRv6);
* no silent GPU->CPU fallback: when ``allow_cpu_fallback`` is false and the
  requested device cannot be honored, the job fails with an explicit error;
* the DLL rule of the production stack is respected: paddlex is imported
  BEFORE paddle (``_preimport_paddlex``);
* lazy model init; predictors are cached and reused across jobs (the
  backend serializes jobs, so one job runs at a time — mutating per-job
  detector params on the cached instance is therefore race-free);
* the worker NEVER writes to the Studio database; it only writes artifacts
  under the job's ``run_dir`` (job_config.json is written by the backend);
* cancellation is checked between stages and between recognition items.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

try:  # stdout must be strict UTF-8 JSON lines
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

_WRITE_LOCK = threading.Lock()
VALID_MODES = ("det_only", "det_paddle", "det_paddle_tesseract")


def emit(obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False, default=str)
    with _WRITE_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


# --------------------------------------------------------------------- logging

class JobLog:
    """Per-job log mirrored to <run_dir>/worker.log and stderr."""

    def __init__(self, run_dir: str, job_id: str):
        self.job_id = job_id
        self.fh = None
        try:
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            self.fh = open(Path(run_dir) / "worker.log", "a", encoding="utf-8")
        except OSError:
            self.fh = None

    def __call__(self, msg: str) -> None:
        stamped = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        if self.fh is not None:
            try:
                self.fh.write(stamped + "\n")
                self.fh.flush()
            except OSError:
                pass
        sys.stderr.write(stamped + "\n")
        sys.stderr.flush()

    def close(self) -> None:
        if self.fh is not None:
            try:
                self.fh.close()
            except OSError:
                pass
            self.fh = None


# ------------------------------------------------------------- model registry

_MODELS: dict = {}
_MODELS_LOCK = threading.Lock()


def _model_dir(job: dict, role: str) -> str:
    if role == "det":
        # Per-job explicit inference dir (registry-resolved fine-tuned export,
        # Phase 06G). The job's ``det_model`` name must stay the official
        # architecture name: paddlex resolves predictor bindings by name and
        # requires the dir's inference.yml Global.model_name to match.
        explicit = job.get("det_model_dir") or ""
        if explicit:
            if not Path(explicit).is_dir():
                raise FileNotFoundError(
                    f"det model dir '{explicit}' not found (job det_model_ref "
                    f"'{job.get('det_model_ref', '')}'). Re-run auto-annotation "
                    "after re-exporting the model."
                )
            return explicit
    name = job["det_model"] if role == "det" else job["rec_model"]
    path = Path(os.path.expanduser(job.get("model_root", ""))) / name
    if not path.is_dir():
        raise FileNotFoundError(
            f"{role} model '{name}' not found in cache directory {path}. "
            "Model downloads are disabled for the Studio worker; populate the "
            "cache (or fix ocr.model_root) and retry."
        )
    return str(path)


def _get_detector(job: dict, mods: dict, log: JobLog):
    """Cached PP-OCRv5_server_det detector (production adapter)."""
    key = (
        "det", job["det_model"], job.get("det_model_dir", ""), job["device"],
        bool(job.get("allow_cpu_fallback", False)),
        float(job["det_params"]["thresh"]),
        float(job["det_params"]["box_thresh"]),
        float(job["det_params"]["unclip_ratio"]),
    )
    with _MODELS_LOCK:
        det = _MODELS.get(key)
        if det is None:
            det = mods["PaddleTextDetector"](
                model_name=job["det_model"],
                model_dir=_model_dir(job, "det"),
                device=job["device"],
                cpu_fallback=bool(job.get("allow_cpu_fallback", False)),
                thresh=float(job["det_params"]["thresh"]),
                box_thresh=float(job["det_params"]["box_thresh"]),
                unclip_ratio=float(job["det_params"]["unclip_ratio"]),
                max_side_limit=int(job["det_params"]["max_side_limit"]),
            )
            _MODELS[key] = det
            log(f"detector created: {key[1]} on {job['device']}")
    return det


def _get_recognizer(job: dict, mods: dict, log: JobLog):
    """Cached PP-OCRv5_server_rec recognizer (production adapter)."""
    key = (
        "rec", job["rec_model"], job["device"],
        bool(job.get("allow_cpu_fallback", False)),
    )
    with _MODELS_LOCK:
        rec = _MODELS.get(key)
        if rec is None:
            rec = mods["PaddleRecRecognizer"](
                model_name=job["rec_model"],
                model_dir=_model_dir(job, "rec"),
                device=job["device"],
                cpu_fallback=bool(job.get("allow_cpu_fallback", False)),
                allow_download=False,
            )
            _MODELS[key] = rec
            log(f"recognizer created: {key[1]} on {job['device']}")
    return rec


# --------------------------------------------------------------- pipeline glue

def _import_pipeline(pipeline_root: str) -> dict:
    """Import the production adapters from the configured pipeline root.

    Follows the Windows DLL rule of the stack: paddlex (and torch inside it)
    must be imported BEFORE paddle. ``_preimport_paddlex`` is part of the
    production detection module and is called before any paddle import.
    """
    if not pipeline_root:
        raise RuntimeError("ocr.pipeline_root is not configured; the worker "
                           "cannot import the drawing_ocr adapters")
    if pipeline_root not in sys.path:
        sys.path.insert(0, pipeline_root)
    from drawing_ocr.detection.ppocr_text_detector import (  # noqa: PLC0415
        PaddleTextDetector,
        _preimport_paddlex,
        resolve_device,
        visualize_detections,
    )
    from drawing_ocr.detection.resolution_policy import ResolutionPolicy  # noqa: E402, PLC0415
    from drawing_ocr.geometry import polygon_bbox  # noqa: PLC0415
    from drawing_ocr.recognition.paddle_rec import PaddleRecRecognizer  # noqa: E402, PLC0415
    from drawing_ocr.recognition.tesseract import TesseractRecognizer  # noqa: E402, PLC0415

    _preimport_paddlex()  # paddlex/torch DLLs load BEFORE paddle
    return {
        "PaddleTextDetector": PaddleTextDetector,
        "PaddleRecRecognizer": PaddleRecRecognizer,
        "TesseractRecognizer": TesseractRecognizer,
        "ResolutionPolicy": ResolutionPolicy,
        "polygon_bbox": polygon_bbox,
        "visualize_detections": visualize_detections,
        "resolve_device": resolve_device,
    }


def _check_device(job: dict, mods: dict) -> str:
    """Honor the requested device; fail loudly when fallback is disabled."""
    device, reason = mods["resolve_device"](job["device"])
    allow = bool(job.get("allow_cpu_fallback", False))
    if not allow and device != job["device"]:
        raise RuntimeError(
            f"requested device '{job['device']}' resolved to '{device}' "
            f"({reason}); CPU fallback is disabled for this Studio "
            "(ocr.allow_cpu_fallback=false)"
        )
    return device


# ------------------------------------------------------------------- job flow

def _load_image(job: dict, log: JobLog):
    import cv2  # noqa: PLC0415

    img = cv2.imread(job["image_path"], cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image: {job['image_path']}")
    log(f"image loaded: {job['image_path']} ({img.shape[1]}x{img.shape[0]})")
    return img


def _stage_detect(job: dict, mods: dict, img, log: JobLog):
    h, w = img.shape[:2]
    resolution = job.get("resolution", {})
    policy_kwargs = {
        "mode": resolution.get("mode", "fixed"),
        "limit_side_len": int(resolution.get("limit_side_len", 1920)),
        "rois": job.get("rois") or None,
    }
    policy = mods["ResolutionPolicy"](**policy_kwargs)
    kw = policy.resolve(w, h)
    det = _get_detector(job, mods, log)
    # Per-job parameters on the cached instance; the backend serializes jobs
    # so exactly one job runs at a time (see module docstring).
    det.limit_side_len = int(kw["limit_side_len"])
    det.max_side_limit = int(kw["max_side_limit"])
    det.dedup_iou = float(job.get("dedup", {}).get("iou", 0.5))
    det.dedup_contain = float(job.get("dedup", {}).get("contain", 0.85))
    detections = det.detect(
        img, rois=kw["rois"], scales=kw["scales"], rois_only=kw["rois_only"],
    )
    log(f"detection done: {len(detections)} regions "
        f"(limit_side_len={det.limit_side_len}, device={det.device})")
    return detections, kw


def _stage_crop(job: dict, mods: dict, img, detections, log: JobLog):
    import cv2  # noqa: PLC0415

    run_dir = Path(job["run_dir"])
    crops_dir = run_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    pad = int(job.get("crop_padding", 2))
    h, w = img.shape[:2]
    crops = []
    skipped = 0
    for d in detections:
        x0, y0, x1, y1 = mods["polygon_bbox"](d.polygon)
        cx0 = max(0, int(x0) - pad)
        cy0 = max(0, int(y0) - pad)
        cx1 = min(w, int(-(-x1 // 1)) + pad)  # ceil
        cy1 = min(h, int(-(-y1 // 1)) + pad)
        if cx1 - cx0 < 2 or cy1 - cy0 < 2:
            skipped += 1
            continue
        crop = img[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            skipped += 1
            continue
        out = crops_dir / f"{d.id}.png"
        if not cv2.imwrite(str(out), crop):
            skipped += 1
            continue
        crops.append((d, crop))
    if skipped:
        log(f"crop stage: {skipped} regions skipped (degenerate/empty)")
    log(f"crop stage: {len(crops)} crops written to {crops_dir}")
    return crops


def _stage_recognize(job: dict, mods: dict, crops, log: JobLog, cancelled):
    hypotheses = []
    mode = job["mode"]
    if mode == "det_only" or not crops:
        return hypotheses
    if mode in ("det_paddle", "det_paddle_tesseract"):
        rec = _get_recognizer(job, mods, log)
        chunk = 8
        for i in range(0, len(crops), chunk):
            if cancelled():
                log("recognition cancelled (paddle stage)")
                return hypotheses
            batch = crops[i:i + chunk]
            results = rec.recognize_batch(
                [c for _, c in batch],
                text_object_ids=[d.id for d, _ in batch],
            )
            for hyp in results:
                hypotheses.append(hyp.to_dict())
        log(f"paddle recognition: {len(hypotheses)} hypotheses")
    if mode == "det_paddle_tesseract":
        tcfg = job.get("tesseract", {})
        tess = mods["TesseractRecognizer"](
            exe=tcfg.get("exe") or None,
            languages=tcfg.get("languages", "eng+vie"),
            psm=int(tcfg.get("psm", 7)),
            oem=int(tcfg.get("oem", 1)),
            timeout=float(tcfg.get("timeout", 30.0)),
        )
        n = 0
        for d, crop in crops:
            if cancelled():
                log("recognition cancelled (tesseract stage)")
                return hypotheses
            hyp = tess.recognize(crop, text_object_id=d.id)
            hypotheses.append(hyp.to_dict())
            n += 1
        log(f"tesseract recognition: {n} hypotheses "
            f"(total {len(hypotheses)})")
    return hypotheses


def _write_artifacts(job: dict, mods: dict, img, detections, hypotheses,
                     summary: dict) -> dict:
    import cv2  # noqa: PLC0415

    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}

    det_path = run_dir / "detections.json"
    det_path.write_text(
        json.dumps([d.to_dict() for d in detections], ensure_ascii=False),
        encoding="utf-8",
    )
    artifacts["detections"] = str(det_path)

    hyp_path = run_dir / "recognition_hypotheses.json"
    hyp_path.write_text(
        json.dumps(hypotheses, ensure_ascii=False), encoding="utf-8",
    )
    artifacts["hypotheses"] = str(hyp_path)

    try:
        overlay = mods["visualize_detections"](img, detections)
        ov_path = run_dir / "overlay.png"
        cv2.imwrite(str(ov_path), overlay)
        artifacts["overlay"] = str(ov_path)
    except Exception as exc:  # overlay is diagnostic only
        print(f"overlay failed: {exc}", file=sys.stderr)

    summary_path = run_dir / "job_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    artifacts["summary"] = str(summary_path)
    artifacts["crops_dir"] = str(run_dir / "crops")
    return artifacts


def _run_job(job: dict, cancelled) -> None:
    job_id = job.get("job_id", "?")
    log = JobLog(job.get("run_dir", "."), job_id)
    t_start = time.perf_counter()
    timings: dict = {}
    try:
        mode = job.get("mode", "det_only")
        if mode not in VALID_MODES:
            raise ValueError(f"unknown mode '{mode}'; valid: {VALID_MODES}")
        emit({"type": "progress", "job_id": job_id, "stage": "initializing",
              "detail": "importing pipeline adapters"})
        mods = _import_pipeline(job.get("pipeline_root", ""))
        _check_device(job, mods)

        emit({"type": "progress", "job_id": job_id, "stage": "initializing",
              "detail": "loading models (lazy)"})
        t0 = time.perf_counter()
        img = _load_image(job, log)
        timings["load_image_s"] = round(time.perf_counter() - t0, 3)

        emit({"type": "progress", "job_id": job_id, "stage": "detecting"})
        t0 = time.perf_counter()
        detections, resolution_kw = _stage_detect(job, mods, img, log)
        timings["detect_s"] = round(time.perf_counter() - t0, 3)
        emit({"type": "progress", "job_id": job_id, "stage": "detecting",
              "detail": {"detections": len(detections)}})
        if cancelled():
            _finish_cancelled(job, mods, img, detections, [], timings, log,
                              job_id)
            return

        emit({"type": "progress", "job_id": job_id, "stage": "cropping"})
        t0 = time.perf_counter()
        crops = _stage_crop(job, mods, img, detections, log)
        timings["crop_s"] = round(time.perf_counter() - t0, 3)
        if cancelled():
            _finish_cancelled(job, mods, img, detections, [], timings, log,
                              job_id)
            return

        emit({"type": "progress", "job_id": job_id, "stage": "recognizing"})
        t0 = time.perf_counter()
        hypotheses = _stage_recognize(job, mods, crops, log, cancelled)
        timings["recognize_s"] = round(time.perf_counter() - t0, 3)

        status = "cancelled" if cancelled() else "completed"
        summary = {
            "job_id": job_id,
            "mode": mode,
            "status": status,
            "image": {"path": job["image_path"],
                      "width": int(img.shape[1]), "height": int(img.shape[0])},
            "device": job["device"],
            "det_model": job["det_model"],
            "det_model_dir": job.get("det_model_dir", ""),
            "det_model_ref": job.get("det_model_ref", ""),
            "det_test_only": bool(job.get("det_test_only", False)),
            "rec_model": job["rec_model"] if mode != "det_only" else None,
            "resolution": resolution_kw,
            "counts": {
                "detections": len(detections),
                "crops": len(crops),
                "hypotheses": len(hypotheses),
            },
            "timings_s": timings,
            "total_s": round(time.perf_counter() - t_start, 3),
        }
        emit({"type": "progress", "job_id": job_id, "stage": "saving"})
        artifacts = _write_artifacts(job, mods, img, detections, hypotheses,
                                     summary)
        emit({"type": "result", "job_id": job_id, "status": status, "error": "",
              "summary": summary, "artifacts": artifacts})
        log(f"job {status} in {summary['total_s']}s")
    except Exception as exc:
        tb = traceback.format_exc(limit=6)
        log(f"job failed: {exc}\n{tb}")
        emit({"type": "result", "job_id": job_id, "status": "failed",
              "error": f"{type(exc).__name__}: {exc}", "summary": {},
              "artifacts": {}, "traceback": tb})
    finally:
        log.close()


def _finish_cancelled(job, mods, img, detections, hypotheses, timings, log,
                      job_id) -> None:
    """Write partial artifacts for a cancelled job, then report cancellation."""
    summary = {
        "job_id": job_id,
        "mode": job.get("mode"),
        "status": "cancelled",
        "image": {"path": job["image_path"],
                  "width": int(img.shape[1]), "height": int(img.shape[0])},
        "device": job["device"],
        "counts": {"detections": len(detections), "hypotheses": len(hypotheses)},
        "timings_s": timings,
    }
    try:
        artifacts = _write_artifacts(job, mods, img, detections, hypotheses,
                                     summary)
    except Exception as exc:
        artifacts = {}
        log(f"cancelled-job artifact write failed: {exc}")
    emit({"type": "result", "job_id": job_id, "status": "cancelled",
          "error": "", "summary": summary, "artifacts": artifacts})
    log("job cancelled")


def _run_recognize_one(job: dict, cancelled) -> None:
    """Recognition-only request for ONE existing polygon (no detection)."""
    job_id = job.get("job_id", "?")
    log = JobLog(job.get("run_dir", "."), job_id)
    try:
        mode = job.get("mode", "det_paddle")
        if mode == "det_only":
            raise ValueError("recognize_one needs a recognition mode "
                             "(det_paddle or det_paddle_tesseract)")
        mods = _import_pipeline(job.get("pipeline_root", ""))
        _check_device(job, mods)
        emit({"type": "progress", "job_id": job_id, "stage": "initializing"})
        img = _load_image(job, log)

        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        poly = np.asarray(job["polygon"], dtype=np.float64).reshape(-1, 2)
        x0, y0, x1, y1 = mods["polygon_bbox"](poly)
        pad = int(job.get("crop_padding", 2))
        h, w = img.shape[:2]
        cx0, cy0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        cx1 = min(w, int(-(-x1 // 1)) + pad)
        cy1 = min(h, int(-(-y1 // 1)) + pad)
        crop = img[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            raise ValueError("polygon crop is empty")
        run_dir = Path(job["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        crop_path = run_dir / "crop.png"
        cv2.imwrite(str(crop_path), crop)

        class _Det:  # minimal stand-in carrying the annotation id
            id = job.get("annotation_code", "single")

        emit({"type": "progress", "job_id": job_id, "stage": "recognizing"})
        hypotheses = _stage_recognize(
            job, mods, [(_Det(), crop)], log, cancelled,
        )
        summary = {
            "job_id": job_id,
            "mode": mode,
            "status": "completed" if not cancelled() else "cancelled",
            "annotation_code": job.get("annotation_code"),
            "counts": {"hypotheses": len(hypotheses)},
            "crop": str(crop_path),
        }
        (run_dir / "recognition_hypotheses.json").write_text(
            json.dumps(hypotheses, ensure_ascii=False), encoding="utf-8",
        )
        emit({"type": "result", "job_id": job_id, "status": summary["status"],
              "error": "", "summary": summary,
              "artifacts": {"hypotheses": str(run_dir /
                                              "recognition_hypotheses.json"),
                            "crop": str(crop_path)}})
    except Exception as exc:
        tb = traceback.format_exc(limit=6)
        log(f"recognize_one failed: {exc}\n{tb}")
        emit({"type": "result", "job_id": job_id, "status": "failed",
              "error": f"{type(exc).__name__}: {exc}", "summary": {},
              "artifacts": {}, "traceback": tb})
    finally:
        log.close()


# ------------------------------------------------------------------ main loop

def main() -> None:
    emit({"type": "ready", "pid": os.getpid(),
          "python": sys.version.split()[0]})
    q: queue.Queue = queue.Queue()
    cancel_event = threading.Event()
    active: list = [None]  # job_id of the running job (main thread only)

    def reader() -> None:
        # Windows: while another thread sits blocked in a blocking stdin
        # ReadFile, C-extension imports (dlopen) in the main thread stall
        # until stdin reaches EOF. Poll the pipe non-blockingly instead:
        # commands still arrive within ~10 ms and heavy imports stay fast.
        os.set_blocking(0, False)
        buf = b""
        while True:
            try:
                chunk = os.read(0, 65536)
            except BlockingIOError:
                time.sleep(0.01)
                continue
            except OSError:
                break
            if not chunk:
                break  # EOF
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    sys.stderr.write(f"bad stdin JSON: {exc}\n")
                    continue
                if obj.get("cmd") == "cancel":
                    # Handled HERE so cancellation works while a job is running.
                    jid = obj.get("job_id")
                    cancelled_active = active[0] == jid
                    if active[0] in (None, jid):
                        cancel_event.set()
                    emit({"type": "cancel_ack", "job_id": jid,
                          "cancelled_active": cancelled_active})
                    continue
                q.put(obj)
        q.put(None)  # EOF -> shutdown

    threading.Thread(target=reader, daemon=True).start()

    while True:
        cmd = q.get()
        if cmd is None:
            break
        ctype = cmd.get("cmd")
        if ctype == "run":
            job = cmd.get("job", {})
            active[0] = job.get("job_id")
            cancel_event.clear()
            _run_job(job, cancel_event.is_set)
            active[0] = None
        elif ctype == "recognize_one":
            job = cmd.get("job", {})
            active[0] = job.get("job_id")
            cancel_event.clear()
            _run_recognize_one(job, cancel_event.is_set)
            active[0] = None
        elif ctype == "shutdown":
            emit({"type": "bye"})
            break
        else:
            emit({"type": "error",
                  "error": f"unknown command '{ctype}'"})
    sys.stderr.write("worker stdin closed; exiting\n")


if __name__ == "__main__":
    main()