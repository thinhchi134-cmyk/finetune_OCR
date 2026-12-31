"""OCR job manager (Phase 03).

Owns the isolated worker subprocess lifecycle and persists its results.
Exactly one job runs at a time (GPU serialization); jobs are queued. The
manager NEVER lets the worker touch the database: it reads the worker's
JSON-line protocol, updates job rows on progress, and on completion reads
the artifacts from the run dir and creates annotation rows itself — with
duplicate protection against existing annotations and a hard rule that
reviewed annotations are never overwritten or re-proposed.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings
from ..database.models import Annotation, Image, OcrJob
from ..training.gpulock import GpuLock
from .annotations import next_ann_code, refresh_image_status

JOB_STATES_QUEUED_LIKE = ("queued",)
FINAL_JOB_STATES = ("completed", "cancelled", "failed")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ------------------------------------------------------- polygon overlap math

def _signed_area(pts: list) -> float:
    """Signed shoelace area (positive for counter-clockwise in math coords)."""
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return acc / 2.0


def _polygon_area(pts: list) -> float:
    """Shoelace area of a simple polygon (list of [x, y])."""
    return abs(_signed_area(pts))


def _bbox(pts: list) -> tuple:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _clip_polygon(subject: list, clip: list) -> list:
    """Sutherland–Hodgman clip. ``clip`` MUST be convex (detection quads are).

    The clipper is normalized to positive orientation first so the inside
    test is correct regardless of the vertex order returned by any engine.
    """
    if _signed_area(clip) < 0:
        clip = clip[::-1]
    output = [tuple(p) for p in subject]
    n = len(clip)
    for i in range(n):
        if not output:
            return []
        cx0, cy0 = clip[i]
        cx1, cy1 = clip[(i + 1) % n]
        ax, ay = cx1 - cx0, cy1 - cy0
        inp = output
        output = []

        def inside(p, ax=ax, ay=ay, cx0=cx0, cy0=cy0):
            return ax * (p[1] - cy0) - ay * (p[0] - cx0) >= 0

        def intersect(p1, p2):
            x1, y1 = p1
            x2, y2 = p2
            bx, by = x2 - x1, y2 - y1
            num = (x1 - cx0) * ay - (y1 - cy0) * ax
            den = ax * by - ay * bx
            if abs(den) < 1e-12:
                return p2
            t = num / den
            return (x1 + t * bx, y1 + t * by)

        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    output.append(intersect(s, e))
                output.append(e)
            elif inside(s):
                output.append(intersect(s, e))
            s = e
    return output


def polygon_overlap(poly_a: list, poly_b: list) -> tuple[float, float]:
    """(iou, contained_fraction) of two polygons; 0.0-safe for degenerates.

    ``poly_b`` is used as the convex clipper (detection quads). Returns
    (intersection / union, intersection / min(area_a, area_b)).
    """
    area_a = _polygon_area(poly_a)
    area_b = _polygon_area(poly_b)
    if area_a <= 1e-9 or area_b <= 1e-9:
        return 0.0, 0.0
    ax0, ay0, ax1, ay1 = _bbox(poly_a)
    bx0, by0, bx1, by1 = _bbox(poly_b)
    if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
        return 0.0, 0.0
    inter = _polygon_area(_clip_polygon(poly_a, poly_b))
    if inter <= 1e-9:
        return 0.0, 0.0
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    contained = inter / min(area_a, area_b)
    return iou, contained


def pick_suggestion(hypotheses: list[dict]) -> str:
    """Best suggested text from engine hypotheses, without fabricating.

    Paddle recognition wins when it produced non-empty text; otherwise the
    Tesseract hypothesis; otherwise "" (never invented).
    """
    for engine in ("paddleocr", "tesseract"):
        for h in hypotheses:
            if (
                h.get("engine") == engine
                and h.get("status") == "ok"
                and (h.get("raw_text") or "").strip()
            ):
                return str(h["raw_text"])
    return ""


def resolve_det_model(session, settings: Settings, ref: str) -> dict | None:
    """Resolve an Auto-OCR detection-model ref to a worker-usable export.

    ``ref`` is a registry model_id (Phase 06G): ``ft:<run_id>`` for a Phase
    05D inference export. Empty/None -> None, i.e. the caller falls back to
    the configured official model (``ocr.det_model`` under ``ocr.model_root``).

    Raises ValueError for unknown or inference-unusable refs. The resolved
    ``model_name`` stays the official architecture name on purpose: paddlex
    resolves predictor bindings by model name and requires the export's
    ``inference.yml`` ``Global.model_name`` to match (fine-tuned exports keep
    ``PP-OCRv5_server_det``); only the directory is swapped.
    """
    from ..evaluation import models_registry

    ref = (ref or "").strip()
    if not ref:
        return None
    models = models_registry.discover_models(session, settings)
    entry = next((m for m in models if m.get("model_id") == ref), None)
    if entry is None:
        raise ValueError(
            f"unknown detection model '{ref}'; "
            "see GET /api/evaluation/models for available models"
        )
    if entry.get("model_type") != "det":
        raise ValueError(f"model '{ref}' is not a detection model")
    if entry.get("needs_prepare_export"):
        raise ValueError(
            f"model '{ref}' is checkpoint-only (needs prepare-export) and "
            "cannot run inference yet"
        )
    yml = (entry.get("inference_artifact_paths") or {}).get("inference_yml", "")
    model_dir = str(Path(yml).parent) if yml else ""
    if not model_dir or not Path(model_dir).is_dir():
        raise ValueError(
            f"model '{ref}' export directory is missing "
            f"({model_dir or '?'}); re-run the Phase 05D export"
        )
    return {
        "model_id": ref,
        "model_dir": model_dir,
        "model_name": entry.get("architecture") or models_registry.ARCHITECTURE,
        "test_only": bool(entry.get("test_only")),
    }


# ------------------------------------------------------------------- manager

class OcrJobManager:
    def __init__(self, settings: Settings, session_factory):
        self.settings = settings
        self._session_factory = session_factory
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._worker_info: Optional[dict] = None
        self._worker_stderr = None
        self._loop_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()  # guards proc.stdin writes
        # Spec §25: shared GPU lock with training/evaluation runs.
        self._gpu_lock = GpuLock(settings.training_runs_dir / ".gpu_lock")

    # ---------------------------------------------------------- capabilities

    def capabilities(self) -> dict:
        ocr = self.settings.ocr
        worker_py = ocr.worker_python
        worker_ok = bool(worker_py) and os.path.isfile(worker_py)
        script = Path(ocr.worker_script)
        script_ok = script.is_file()
        pipeline_root = Path(ocr.pipeline_root) if ocr.pipeline_root else None
        pkg = pipeline_root / "drawing_ocr" if pipeline_root else None
        pipeline_ok = bool(pkg and pkg.is_dir() and (pkg / "__init__.py").is_file())
        det_dir = Path(os.path.expanduser(ocr.model_root)) / ocr.det_model
        rec_dir = Path(os.path.expanduser(ocr.model_root)) / ocr.rec_model
        det_cached = det_dir.is_dir()
        rec_cached = rec_dir.is_dir()
        tess_exe = ocr.tesseract_exe
        tess_ok = bool(tess_exe) and (
            shutil.which(tess_exe) is not None or os.path.isfile(tess_exe)
        )
        base = worker_ok and script_ok and pipeline_ok and det_cached
        modes = {
            "det_only": base,
            "det_paddle": base and rec_cached,
            "det_paddle_tesseract": base and rec_cached and tess_ok,
        }
        warnings = []
        if not worker_ok:
            warnings.append("ocr.worker_python is not configured or missing")
        if not script_ok:
            warnings.append(f"worker script not found: {script}")
        if not pipeline_ok:
            warnings.append(
                "drawing_ocr adapters not found under ocr.pipeline_root "
                f"({ocr.pipeline_root!r})"
            )
        if base and not rec_cached:
            warnings.append(f"rec model not cached: {rec_dir}")
        if modes["det_paddle"] and not tess_ok:
            warnings.append(f"tesseract not found: {tess_exe}")
        with self._lock:
            worker_alive = self._proc is not None and self._proc.poll() is None
            worker_info = dict(self._worker_info or {})
        worker_info["alive"] = worker_alive
        return {
            "worker_python": worker_py,
            "worker_python_exists": worker_ok,
            "worker_script": str(script),
            "pipeline_root": ocr.pipeline_root,
            "det_model": ocr.det_model,
            "det_model_cached": det_cached,
            "rec_model": ocr.rec_model,
            "rec_model_cached": rec_cached,
            "model_root": ocr.model_root,
            "device": ocr.device,
            "allow_cpu_fallback": ocr.allow_cpu_fallback,
            "resolution": {
                "mode": ocr.resolution_mode,
                "limit_side_len": ocr.limit_side_len,
            },
            "tesseract": {
                "exe": tess_exe,
                "exists": tess_ok,
                "languages": ocr.tesseract_languages,
            },
            "modes": modes,
            "worker": worker_info,
            "warnings": warnings,
            "ready": any(modes.values()),
        }

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._fail_stale_jobs()
        if self._loop_thread is None or not self._loop_thread.is_alive():
            self._stop.clear()
            self._loop_thread = threading.Thread(
                target=self._loop, name="ocr-job-manager", daemon=True,
            )
            self._loop_thread.start()

    def _fail_stale_jobs(self) -> None:
        """Jobs left pending by a previous server process can never finish."""
        session = self._session_factory()
        try:
            stale = session.scalars(
                select(OcrJob).where(
                    OcrJob.status.notin_(FINAL_JOB_STATES)
                )
            ).all()
            for job in stale:
                job.status = "failed"
                job.error = "server restarted while the job was pending"
                job.finished_at = _utcnow()
            if stale:
                session.commit()
        finally:
            session.close()

    def shutdown(self) -> None:
        self._stop.set()
        self._send_cmd({"cmd": "shutdown"})
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._queue.put(None)

    def _ensure_worker(self) -> None:
        """Spawn the worker process if needed; wait for its ready line."""
        if self._proc is not None and self._proc.poll() is None:
            return
        ocr = self.settings.ocr
        if not ocr.worker_python or not os.path.isfile(ocr.worker_python):
            raise RuntimeError(
                f"OCR worker interpreter not configured/found: {ocr.worker_python!r}"
            )
        if not Path(ocr.worker_script).is_file():
            raise RuntimeError(f"OCR worker script not found: {ocr.worker_script}")
        log_path = self.settings.workspace / "ocr_worker.stderr.log"
        self._worker_stderr = open(log_path, "a", encoding="utf-8")
        self._proc = subprocess.Popen(
            [ocr.worker_python, str(ocr.worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._worker_stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,  # line buffered
        )
        # Wait for the ready handshake (bounded).
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                code = self._proc.poll()
                raise RuntimeError(
                    f"OCR worker exited during startup (code {code}); see "
                    f"{log_path}"
                )
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "ready":
                with self._lock:
                    self._worker_info = msg
                return
        raise RuntimeError("OCR worker did not become ready within 60s")

    def _send_cmd(self, cmd: dict) -> bool:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        try:
            with self._write_lock:
                proc.stdin.write(json.dumps(cmd, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    # -------------------------------------------------------------- enqueue

    def submit_job(
        self,
        image: Image,
        mode: str,
        resolution_mode: str | None = None,
        limit_side_len: int | None = None,
        rois: list | None = None,
        det_model: str | None = None,
    ) -> OcrJob:
        ocr = self.settings.ocr
        # Resolve the detection model BEFORE queueing: an invalid ref must
        # fail with 400, never leave a queued job row behind.
        det_resolution = None
        if det_model and det_model.strip():
            session = self._session_factory()
            try:
                det_resolution = resolve_det_model(
                    session, self.settings, det_model
                )
            finally:
                session.close()
        session = self._session_factory()
        try:
            job = OcrJob(
                project_id=image.project_id,
                image_id=image.id,
                status="queued",
                mode=mode,
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            job_id = job.id
        finally:
            session.close()

        run_dir = self.settings.ocr_run_dir(image.project_id, job_id)
        payload = {
            "job_id": job_id,
            "image_path": image.stored_path,
            "run_dir": str(run_dir),
            "mode": mode,
            "pipeline_root": ocr.pipeline_root,
            "det_model": (det_resolution or {}).get("model_name") or ocr.det_model,
            "det_model_dir": (det_resolution or {}).get("model_dir", ""),
            "det_model_ref": (det_resolution or {}).get("model_id", ""),
            "det_test_only": bool((det_resolution or {}).get("test_only", False)),
            "rec_model": ocr.rec_model,
            "model_root": ocr.model_root,
            "device": ocr.device,
            "allow_cpu_fallback": ocr.allow_cpu_fallback,
            "resolution": {
                "mode": resolution_mode or ocr.resolution_mode,
                "limit_side_len": int(limit_side_len or ocr.limit_side_len),
            },
            "rois": rois or [],
            "det_params": {
                "thresh": ocr.det_thresh,
                "box_thresh": ocr.det_box_thresh,
                "unclip_ratio": ocr.det_unclip_ratio,
                "max_side_limit": ocr.det_max_side_limit,
            },
            "crop_padding": ocr.crop_padding,
            "dedup": {"iou": ocr.dedup_iou, "contain": ocr.dedup_contain},
            "tesseract": {
                "exe": ocr.tesseract_exe,
                "languages": ocr.tesseract_languages,
                "psm": ocr.tesseract_psm,
                "oem": ocr.tesseract_oem,
                "timeout": ocr.tesseract_timeout,
            },
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "job_config.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Record the artifact location on the job row.
        session = self._session_factory()
        try:
            job = session.get(OcrJob, job_id)
            if job is not None:
                job.run_dir = str(run_dir)
                session.commit()
        finally:
            session.close()
        done = threading.Event()
        holder: dict = {}
        self._queue.put(
            {"kind": "run", "job_id": job_id, "payload": payload,
             "done": done, "holder": holder}
        )
        return job

    def submit_recognize_one(
        self, annotation: Annotation, image: Image, mode: str
    ) -> dict:
        """Synchronous single-polygon recognition (waits for the worker)."""
        ocr = self.settings.ocr
        job_id = f"rec_{annotation.ann_code}_{int(time.time())}"
        run_dir = self.settings.ocr_run_dir(image.project_id, job_id)
        payload = {
            "job_id": job_id,
            "image_path": image.stored_path,
            "run_dir": str(run_dir),
            "mode": mode,
            "pipeline_root": ocr.pipeline_root,
            "det_model": ocr.det_model,
            "rec_model": ocr.rec_model,
            "model_root": ocr.model_root,
            "device": ocr.device,
            "allow_cpu_fallback": ocr.allow_cpu_fallback,
            "resolution": {"mode": "fixed", "limit_side_len": 0},
            "det_params": {
                "thresh": ocr.det_thresh,
                "box_thresh": ocr.det_box_thresh,
                "unclip_ratio": ocr.det_unclip_ratio,
                "max_side_limit": ocr.det_max_side_limit,
            },
            "crop_padding": ocr.crop_padding,
            "polygon": json.loads(annotation.polygon),
            "annotation_code": annotation.ann_code,
            "tesseract": {
                "exe": ocr.tesseract_exe,
                "languages": ocr.tesseract_languages,
                "psm": ocr.tesseract_psm,
                "oem": ocr.tesseract_oem,
                "timeout": ocr.tesseract_timeout,
            },
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "job_config.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        done = threading.Event()
        holder: dict = {}
        self._queue.put(
            {"kind": "recognize_one", "job_id": job_id, "payload": payload,
             "done": done, "holder": holder}
        )
        finished = done.wait(timeout=max(180.0, ocr.worker_timeout_s))
        if not finished:
            return {"status": "timeout",
                    "error": "recognition did not finish within the wait window",
                    "hypotheses": []}
        return holder

    def cancel_job(self, job_id: str) -> bool:
        session = self._session_factory()
        try:
            job = session.get(OcrJob, job_id)
            if job is None:
                return False
            if job.status in FINAL_JOB_STATES:
                return False
            job.cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = _utcnow()
            session.commit()
            sent = self._send_cmd({"cmd": "cancel", "job_id": job_id})
            return True if sent or job.status == "cancelled" else sent
        finally:
            session.close()

    # ------------------------------------------------------------ worker loop

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                self._run_item(item)
            except Exception:
                import traceback

                traceback.print_exc()
                self._fail_item(item, "internal manager error")
            finally:
                item["done"].set()

    def _run_item(self, item: dict) -> None:
        job_id = item["job_id"]
        kind = item["kind"]
        # A cancel that arrived while the job was queued or the worker was
        # starting must not be overwritten by a late run: skip execution.
        session = self._session_factory()
        try:
            job = session.get(OcrJob, job_id)
            already_cancelled = job is not None and job.status == "cancelled"
        finally:
            session.close()
        if already_cancelled:
            item["holder"]["status"] = "cancelled"
            return
        # Spec §25: OCR annotation is GPU-heavy — wait for the shared GPU
        # lock (held by training/evaluation runs), then hold it for this job.
        owner = f"ocr:{job_id}"
        if not self._acquire_gpu_lock(owner, job_id):
            item["holder"]["status"] = "cancelled"
            return
        try:
            self._run_item_inner(item, kind, job_id)
        finally:
            self._gpu_lock.release(owner)

    def _acquire_gpu_lock(self, owner: str, job_id: str) -> bool:
        """Block until the shared GPU lock is held (stale locks are broken).

        Returns False when the job was cancelled or the manager is stopping;
        the caller must then skip execution.
        """
        while not self._stop.is_set():
            acquired, _ = self._gpu_lock.acquire(owner)
            if acquired:
                # Re-check cancellation after a potentially long wait.  A
                # missing row is NOT cancelled (recognize_one uses a
                # synthetic job_id with no ocr_jobs row).
                session = self._session_factory()
                try:
                    job = session.get(OcrJob, job_id)
                    cancelled = job is not None and job.status == "cancelled"
                finally:
                    session.close()
                if not cancelled:
                    return True
                self._gpu_lock.release(owner)
                return False
            session = self._session_factory()
            try:
                job = session.get(OcrJob, job_id)
                cancelled = job is not None and job.status == "cancelled"
            finally:
                session.close()
            if cancelled:
                return False
            time.sleep(1.0)
        return False

    def _run_item_inner(self, item: dict, kind: str, job_id: str) -> None:
        try:
            self._ensure_worker()
        except Exception as exc:
            self._fail_item(item, str(exc))
            return
        if kind == "recognize_one":
            cmd = {"cmd": "recognize_one", "job": item["payload"]}
        else:
            cmd = {"cmd": "run", "job": item["payload"]}
        if not self._send_cmd(cmd):
            self._fail_item(item, "failed to send command to OCR worker")
            return

        ocr = self.settings.ocr
        deadline = time.monotonic() + float(ocr.worker_timeout_s)
        timed_out = threading.Event()
        kill_timer: Optional[threading.Timer] = None

        def on_timeout():
            timed_out.set()
            self._send_cmd({"cmd": "cancel", "job_id": job_id})
            kill_timer = threading.Timer(15.0, self._kill_worker)
            kill_timer.start()

        try:
            while True:
                if not timed_out.is_set() and time.monotonic() > deadline:
                    threading.Thread(target=on_timeout, daemon=True).start()
                proc = self._proc
                if proc is None:
                    self._fail_item(item, "worker process lost")
                    return
                line = proc.stdout.readline()
                if not line:
                    code = proc.poll()
                    if timed_out.is_set():
                        self._fail_item(item, "worker timed out and was killed")
                    else:
                        self._fail_item(
                            item, f"worker exited unexpectedly (code {code})"
                        )
                    return
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mtype = msg.get("type")
                if mtype == "progress":
                    self._on_progress(job_id, msg)
                elif mtype == "result":
                    if kill_timer is not None:
                        kill_timer.cancel()
                    self._on_result(item, msg)
                    return
                elif mtype == "error":
                    if kill_timer is not None:
                        kill_timer.cancel()
                    self._fail_item(item, msg.get("error", "worker error"))
                    return
                elif mtype == "bye":
                    self._fail_item(item, "worker shut down mid-job")
                    return
        finally:
            if kill_timer is not None:
                kill_timer.cancel()

    def _kill_worker(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    def _on_progress(self, job_id: str, msg: dict) -> None:
        stage = msg.get("stage")
        if stage not in ("initializing", "detecting", "cropping",
                         "recognizing", "saving"):
            return
        session = self._session_factory()
        try:
            job = session.get(OcrJob, job_id)
            if job is None or job.status in FINAL_JOB_STATES:
                return
            job.status = stage
            if job.started_at is None:
                job.started_at = _utcnow()
            session.commit()
        finally:
            session.close()

    def _fail_item(self, item: dict, error: str) -> None:
        session = self._session_factory()
        try:
            job = session.get(OcrJob, item["job_id"])
            if job is not None and job.status not in FINAL_JOB_STATES:
                job.status = "failed"
                job.error = error[:4000]
                job.finished_at = _utcnow()
                session.commit()
            item["holder"]["status"] = "failed"
            item["holder"]["error"] = error
        finally:
            session.close()

    def _on_result(self, item: dict, msg: dict) -> None:
        status = msg.get("status", "failed")
        error = msg.get("error", "")
        summary = msg.get("summary", {}) or {}
        job_id = item["job_id"]
        if item["kind"] == "recognize_one":
            item["holder"]["status"] = status
            item["holder"]["error"] = error
            item["holder"]["summary"] = summary
            hyp_path = Path(
                (msg.get("artifacts") or {}).get("hypotheses", "")
            )
            hypotheses = []
            if hyp_path.is_file():
                try:
                    hypotheses = json.loads(hyp_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    hypotheses = []
            item["holder"]["hypotheses"] = hypotheses
            return

        run_dir = Path(item["payload"]["run_dir"])
        detections, hypotheses = [], []
        det_path = run_dir / "detections.json"
        hyp_path = run_dir / "recognition_hypotheses.json"
        if det_path.is_file():
            try:
                detections = json.loads(det_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                detections = []
        if hyp_path.is_file():
            try:
                hypotheses = json.loads(hyp_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                hypotheses = []

        session = self._session_factory()
        try:
            job = session.get(OcrJob, job_id)
            if job is None:
                return
            if job.status == "cancelled" and status != "cancelled":
                # Cancel won the race (queued/starting); keep cancelled and
                # discard the late result — no annotations are persisted.
                job.finished_at = job.finished_at or _utcnow()
                session.commit()
                return
            if status == "failed":
                job.status = "failed"
                job.error = error[:4000]
                job.finished_at = _utcnow()
                session.commit()
                return
            image = session.get(Image, job.image_id)
            counts = self._persist_detections(
                session, job, image, detections, hypotheses, summary, status
            )
            job.status = status
            job.detections_count = counts["detections"]
            job.proposed_count = counts["proposed"]
            job.duplicates_skipped = counts["duplicates"]
            job.reviewed_untouched = counts["reviewed_untouched"]
            job.device = str(summary.get("device", "")) or job.device
            job.error = error[:4000] if status == "cancelled" else ""
            job.finished_at = _utcnow()
            if image is not None:
                refresh_image_status(session, image)
            session.commit()
        finally:
            session.close()

    def _persist_detections(
        self, session: Session, job: OcrJob, image: Optional[Image],
        detections: list[dict], hypotheses: list[dict], summary: dict,
        status: str,
    ) -> dict:
        """Create annotation rows for non-duplicate detections.

        Existing annotations are NEVER modified here (reviewed protection);
        overlapping detections are counted and skipped.
        """
        ocr = self.settings.ocr
        iou_thresh = ocr.dedup_iou
        contain_thresh = ocr.dedup_contain
        counts = {"detections": len(detections), "proposed": 0,
                  "duplicates": 0, "reviewed_untouched": 0, "degenerate": 0}
        if image is None:
            return counts

        hyp_by_det: dict[str, list] = {}
        for h in hypotheses:
            key = h.get("text_object_id") or ""
            hyp_by_det.setdefault(key, []).append(h)

        existing = session.scalars(
            select(Annotation).where(Annotation.image_id == image.id)
        ).all()
        existing_polys: list[tuple[Annotation, list]] = [
            (a, json.loads(a.polygon)) for a in existing
        ]

        det_model = summary.get("det_model") or ocr.det_model
        det_ref = summary.get("det_model_ref") or ""
        det_test_only = bool(summary.get("det_test_only"))
        device = summary.get("device") or ""
        resolution = summary.get("resolution") or {}
        for det in detections:
            poly = det.get("polygon") or []
            if len(poly) < 3:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            if abs(_polygon_area(poly)) < 4.0 or (
                (max(xs) - min(xs)) < 2 or (max(ys) - min(ys)) < 2
            ):
                # DET artifacts (zero-width slits, collapsed slivers with
                # duplicated vertices): zero-area boxes that overlap math
                # cannot match. Never propose them; raw detections stay in
                # detections.json for diagnostics.
                counts["degenerate"] += 1
                continue
            target = None
            for ann, ann_poly in existing_polys:
                iou, contained = polygon_overlap(poly, ann_poly)
                if iou > iou_thresh or contained > contain_thresh:
                    target = ann
                    break
            if target is not None:
                if (
                    target.status == "reviewed"
                    or target.geometry_status == "reviewed"
                ):
                    counts["reviewed_untouched"] += 1
                else:
                    counts["duplicates"] += 1
                continue
            dh = hyp_by_det.get(det.get("id", ""), [])
            suggested = pick_suggestion(dh)
            ann = Annotation(
                project_id=image.project_id,
                image_id=image.id,
                ann_code=next_ann_code(session, image.project_id),
                polygon=json.dumps(poly),
                transcription="",
                orientation=0,
                ignore=False,
                status="proposed",
                source="ocr",
                ocr_hypotheses=json.dumps(dh, ensure_ascii=False),
                suggested_transcription=suggested,
                geometry_status="proposed",
                transcription_status="proposed" if suggested else "missing",
                text_presence="unknown",
                provenance=json.dumps({
                    "detector": f"{det_model}@{device}" if device else det_model,
                    "det_model_ref": det_ref,
                    "det_test_only": det_test_only,
                    "job_id": job.id,
                    "resolution_policy": (
                        f"{resolution.get('mode', '?')}:"
                        f"{resolution.get('limit_side_len', '?')}"
                    ),
                    "inference_max_side": resolution.get("limit_side_len"),
                    "det_id": det.get("id"),
                    "bbox": det.get("bbox"),
                    "confidence": det.get("confidence"),
                }),
            )
            session.add(ann)
            existing_polys.append((ann, poly))
            counts["proposed"] += 1
        return counts