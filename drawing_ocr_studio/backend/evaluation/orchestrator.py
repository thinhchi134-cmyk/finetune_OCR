"""Phase 06D — evaluation orchestration.

Owns the full lifecycle of a detection-evaluation run:

    created → queued → preflight → initializing → (worker stages) →
    completed | failed | cancelled        (preflight gating → blocked)

Design rules (spec PHASE_06, docs/DECISIONS.md D6-1…D6-7):

* The backend NEVER imports paddle. Evaluation runs as an isolated
  subprocess: ``<training_python> scripts/phase06_eval_worker.py --config
  <run_dir>/eval_config.json`` (approved global interpreter; the official
  PaddleOCR repo goes on sys.path inside the worker).
* Metrics are ONLY what the worker writes from the official evaluator
  (evaluation_report.json); the backend never recomputes detection metrics.
* Only ONE evaluation may hold the GPU at a time — the SAME shared
  ``training_runs/.gpu_lock`` used by training (spec §25); OCR annotation
  jobs wait on that lock too (services/ocr_jobs.py).
* Checkpoint-only models are prepared via the official
  ``tools/export_model.py`` (evaluation/prepare.py) before the worker runs;
  the worker consumes inference models only.
* The held-out ``test`` partition requires an explicit authorization record
  (``authorized`` + ``note``); eligibility, checksums and split isolation
  are re-verified in preflight.
* On backend restart, runs stuck in an active state are recovered to
  ``failed`` ("interrupted"); ``created``/``blocked`` runs stay startable.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from ..config import APP_ROOT, Settings
from ..database.models import DatasetVersion, EvaluationEvent, EvaluationRun
from ..training import environment, gpulock
from ..training.runs import new_run_id
from . import contracts, eligibility, models_registry, prepare

#: Worker stages mirrored into EvaluationRun.status (contracts.EVAL_STATES).
WORKER_STAGES = {
    "preflight", "initializing", "warming_up", "evaluating", "matching",
    "analyzing", "generating_artifacts", "verifying",
}
#: States considered "active" for restart recovery.
ACTIVE_STATES = {"queued", "preflight", "cancelling"} | WORKER_STAGES

#: Grace period before terminating a worker that ignores the CANCEL flag.
CANCEL_GRACE_S = 120.0

ARTIFACT_CAP = 5000
ERRORS_CAP = 5000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _count_lines(path: Path) -> int:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


class OrchestratorError(ValueError):
    """User-facing error (bad input, blocked gate, invalid state)."""


class _PumpState:
    def __init__(self) -> None:
        self.last_stage: str | None = None


class EvaluationOrchestrator:
    def __init__(self, settings: Settings, session_factory,
                 worker_script: str | None = None) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.worker_script = Path(worker_script) if worker_script else (
            APP_ROOT / "scripts" / "phase06_eval_worker.py")
        # Spec §25: ONE shared lock for training / evaluation / OCR jobs.
        self.gpu_lock = gpulock.GpuLock(settings.training_runs_dir / ".gpu_lock")
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._timers: dict[str, threading.Timer] = {}
        self._loop_thread: threading.Thread | None = None
        self._env_cache: tuple[float, dict] | None = None

    # ------------------------------------------------------------- service

    def start(self) -> None:
        self._recover_stale_runs()
        self._loop_thread = threading.Thread(
            target=self._safe_loop, name="evaluation-orchestrator", daemon=True)
        self._loop_thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._queue.put(None)
        with self._state_lock:
            procs = dict(self._procs)
            timers = dict(self._timers)
        for t in timers.values():
            t.cancel()
        for proc in procs.values():
            try:
                proc.terminate()
            except OSError:
                pass
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=10)

    def _safe_loop(self) -> None:
        try:
            self._loop()
        except Exception:  # pragma: no cover — keep the server alive
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                break
            try:
                self._execute(item)
            except Exception as e:  # pragma: no cover — defensive
                self._finalize_error(item, f"orchestrator error: {e}")

    # ------------------------------------------------------------ recovery

    def _recover_stale_runs(self) -> None:
        """Runs interrupted by a backend restart become ``failed``."""
        session = self.session_factory()
        try:
            runs = session.scalars(
                select(EvaluationRun).where(
                    EvaluationRun.status.in_(sorted(ACTIVE_STATES))
                )
            ).all()
            for run in runs:
                run.status = "failed"
                run.error = "interrupted by backend restart"
                run.finished_at = _utcnow()
                session.add(EvaluationEvent(
                    run_id=run.id, level="error",
                    message="recovery: run interrupted by backend restart"))
            session.commit()
        finally:
            session.close()
        # Break a lock left behind by a dead process (best-effort).
        status = self.gpu_lock.status()
        if status and status.get("stale"):
            self.gpu_lock.release()

    # -------------------------------------------------------------- queries

    def environment_report(self, force: bool = False, max_age_s: float = 300.0) -> dict:
        now = time.time()
        if not force and self._env_cache and now - self._env_cache[0] < max_age_s:
            return self._env_cache[1]
        report = environment.collect_environment(self.settings)
        self._env_cache = (now, report)
        return report

    def capabilities(self) -> dict:
        return {
            "capabilities": contracts.capabilities_report(),
            "worker_script": str(self.worker_script),
            "worker_script_exists": self.worker_script.is_file(),
            "gpu_lock": self.gpu_lock.status(),
            "model_dir_rule": "contracts.model_dir_name",
        }

    def list_datasets(self) -> list[dict]:
        session = self.session_factory()
        try:
            versions = session.scalars(
                select(DatasetVersion).order_by(DatasetVersion.created_at.desc())
            ).all()
            out = []
            for v in versions:
                det = Path(v.dataset_dir) / "det"
                val_p, test_p = det / "val.txt", det / "test.txt"
                blocking = []
                try:
                    report = json.loads(
                        (Path(v.dataset_dir) / "validation_report.json")
                        .read_text(encoding="utf-8"))
                    blocking = report.get("blocking_errors") or []
                except (OSError, ValueError):
                    blocking = ["validation_report.json missing or unreadable"]
                out.append({
                    "dataset_id": v.dataset_id,
                    "version_label": v.version_label,
                    "dataset_dir": v.dataset_dir,
                    "model_family": v.model_family,
                    "label_format_version": v.label_format_version,
                    "created_at": v.created_at.isoformat() if v.created_at else "",
                    "det_val_lines": _count_lines(val_p),
                    "det_test_lines": _count_lines(test_p),
                    "blocking_errors": len(blocking),
                    "usable_for_evaluation": (
                        val_p.is_file() and val_p.stat().st_size > 0),
                })
            return out
        finally:
            session.close()

    def list_models(self, dataset_id: str = "", version_label: str = "") -> list[dict]:
        session = self.session_factory()
        try:
            models = models_registry.discover_models(session, self.settings)
            if dataset_id and version_label:
                cont = {c["model_id"]: c for c in
                        models_registry.contamination_report(
                            session, self.settings, models, dataset_id,
                            version_label)}
                for m in models:
                    c = cont.get(m["model_id"]) or {}
                    m["contaminated"] = c.get("contaminated", False)
                    m["independence"] = c.get("independence", "unknown")
            return models
        finally:
            session.close()

    def list_runs(self) -> list[dict]:
        session = self.session_factory()
        try:
            runs = session.scalars(
                select(EvaluationRun).order_by(EvaluationRun.created_at.desc())
            ).all()
            return [self.run_summary(r) for r in runs]
        finally:
            session.close()

    def get_run(self, run_id: str) -> EvaluationRun | None:
        session = self.session_factory()
        try:
            run = session.scalars(
                select(EvaluationRun).where(
                    (EvaluationRun.run_id == run_id)
                    | (EvaluationRun.id == run_id)
                )
            ).first()
            if run is not None:
                session.expunge(run)
            return run
        finally:
            session.close()

    def _require_run(self, run_id: str) -> EvaluationRun:
        run = self.get_run(run_id)
        if run is None:
            raise OrchestratorError(f"evaluation run not found: {run_id}")
        return run

    def run_summary(self, run: EvaluationRun) -> dict:
        try:
            models = json.loads(run.models or "[]")
        except ValueError:
            models = []
        return {
            "run_id": run.run_id,
            "status": run.status,
            "dataset_id": run.dataset_id,
            "dataset_version": run.dataset_version,
            "partition": run.partition,
            "mode": run.mode,
            "models": [{"model_id": m.get("model_id"), "name": m.get("name"),
                        "kind": m.get("kind"), "test_only": m.get("test_only")}
                       for m in models if isinstance(m, dict)],
            "any_test_only": any(
                bool(m.get("test_only")) for m in models if isinstance(m, dict)),
            "baseline_model_id": run.baseline_model_id,
            "current_model": run.current_model,
            "progress_message": run.progress_message,
            "processed_images": run.processed_images,
            "total_images": run.total_images,
            "failed_images": run.failed_images,
            "error": run.error,
            "duration_s": run.duration_s,
            "config_hash": run.config_hash,
            "cancel_requested": run.cancel_requested,
            "created_at": run.created_at.isoformat() if run.created_at else "",
            "started_at": run.started_at.isoformat() if run.started_at else "",
            "finished_at": run.finished_at.isoformat() if run.finished_at else "",
        }

    def run_detail(self, run_id: str) -> dict:
        run = self._require_run(run_id)
        detail = self.run_summary(run)

        def _j(col: str, default):
            try:
                return json.loads(getattr(run, col) or "") or default
            except ValueError:
                return default

        detail.update({
            "run_dir": run.run_dir,
            "models_full": _j("models", []),
            "config": _j("config", {}),
            "authorization": _j("authorization", {}),
            "process_info": _j("process_info", {}),
            "metrics_summary": _j("metrics_summary", {}),
        })
        detail["events"] = self.run_events(run.run_id, limit=100)
        return detail

    def run_events(self, run_id: str, limit: int = 100) -> list[dict]:
        run = self._require_run(run_id)
        session = self.session_factory()
        try:
            events = session.scalars(
                select(EvaluationEvent)
                .where(EvaluationEvent.run_id == run.id)
                .order_by(EvaluationEvent.ts.desc())
                .limit(limit)
            ).all()
            return [{"level": e.level, "message": e.message,
                     "ts": e.ts.isoformat() if e.ts else ""}
                    for e in reversed(list(events))]
        finally:
            session.close()

    def logs_tail(self, run_id: str, offset: int = 0, limit: int = 200) -> dict:
        run = self._require_run(run_id)
        log_path = Path(run.run_dir) / "evaluation.log"
        lines: list[str] = []
        if log_path.is_file():
            lines = log_path.read_text(encoding="utf-8",
                                       errors="replace").splitlines()
        chunk = lines[offset: offset + limit]
        return {"run_id": run.run_id, "lines": chunk,
                "next_offset": offset + len(chunk), "total_lines": len(lines),
                "eof": offset + len(chunk) >= len(lines)}

    def progress_snapshot(self, run_id: str) -> dict | None:
        run = self._require_run(run_id)
        try:
            return json.loads(
                (Path(run.run_dir) / "progress.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------ create

    def create_run(self, cfg: contracts.EvalConfig) -> dict:
        """Validate, scaffold and queue a new evaluation run."""
        errs = contracts.config_errors(cfg)
        if errs:
            raise OrchestratorError("; ".join(errs))
        run_id = new_run_id("eval")
        session = self.session_factory()
        try:
            ver = session.scalars(
                select(DatasetVersion).where(
                    DatasetVersion.dataset_id == cfg.dataset_id,
                    DatasetVersion.version_label == cfg.dataset_version,
                )
            ).one_or_none()
            if ver is None:
                raise OrchestratorError(
                    f"dataset version not found: "
                    f"{cfg.dataset_id}@{cfg.dataset_version}")
            models_full = models_registry.discover_models(session, self.settings)
            by_id = {m["model_id"]: m for m in models_full}
            missing = [m.model_id for m in cfg.models if m.model_id not in by_id]
            if missing:
                raise OrchestratorError(f"unknown model_id(s): {', '.join(missing)}")
            selected = []
            for sel in cfg.models:
                m = dict(by_id[sel.model_id])
                m["config"] = dict(sel.config or {})  # mode B per-model overrides
                selected.append(m)
            run_dir = self.settings.evaluation_runs_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            config_json = json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2)
            run = EvaluationRun(
                run_id=run_id,
                status="created",
                dataset_id=cfg.dataset_id,
                dataset_version=cfg.dataset_version,
                partition=cfg.partition,
                mode=cfg.mode,
                models=json.dumps(selected, ensure_ascii=False),
                baseline_model_id=cfg.baseline_model_id,
                config=config_json,
                config_hash=hashlib.sha256(
                    config_json.encode("utf-8")).hexdigest(),
                run_dir=str(run_dir),
                authorization=json.dumps(
                    cfg.test_authorization or {}, ensure_ascii=False),
                progress_message="created",
            )
            session.add(run)
            session.flush()  # populate run.id (column default) for the event
            session.add(EvaluationEvent(
                run_id=run.id, level="info",
                message=f"run created: partition={cfg.partition} mode={cfg.mode} "
                        f"models={len(selected)} baseline={cfg.baseline_model_id}"))
            session.commit()
        finally:
            session.close()
        self._queue.put(run_id)
        return self.run_summary(self._require_run(run_id))

    def start_run(self, run_id: str) -> dict:
        """(Re-)queue a ``created``/``blocked`` run after fixes."""
        run = self._require_run(run_id)
        if run.status not in ("created", "blocked"):
            raise OrchestratorError(
                f"run is {run.status!r}; only created/blocked runs can be started")
        self._queue.put(run.run_id)
        return self.run_summary(self._require_run(run_id))

    # ---------------------------------------------------------- preflight

    def preflight(self, run: EvaluationRun) -> dict:
        """Blocking/warning checks before launch. Never raises (§24)."""
        checks: list[dict] = []

        def add(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
            checks.append({"name": name, "ok": bool(ok), "detail": detail,
                           "blocking": blocking})

        env = self.environment_report()
        tp = env.get("training_python") or {}
        add("training_python", "error" not in tp,
            tp.get("error") or f"python {tp.get('python')} @ {tp.get('executable')}")
        pkgs = tp.get("packages") or {}
        add("paddle_installed",
            bool(pkgs.get("paddlepaddle") or pkgs.get("paddlepaddle-gpu")),
            f"paddlepaddle={pkgs.get('paddlepaddle')}, "
            f"paddlepaddle-gpu={pkgs.get('paddlepaddle-gpu')}")
        repo = env.get("repo") or {}
        add("repo", bool(repo.get("exists")) and repo.get("base_config_exists"),
            f"commit={repo.get('commit')} base_config_exists={repo.get('base_config_exists')}")
        add("worker_script", self.worker_script.is_file(), str(self.worker_script))
        gpu = env.get("gpu")
        add("gpu", gpu is not None,
            (gpu["gpus"][0]["name"] if gpu and gpu.get("gpus") else "no GPU "
             "(evaluation would fall back to CPU — not recommended)"),
            blocking=False)

        # frozen config validity
        errs = _config_validation_errors(run)
        add("config_valid", not errs, "; ".join(errs) or "frozen config OK")

        # dataset version + eligibility for the chosen partition
        session = self.session_factory()
        try:
            ver = session.scalars(
                select(DatasetVersion).where(
                    DatasetVersion.dataset_id == run.dataset_id,
                    DatasetVersion.version_label == run.dataset_version,
                )
            ).one_or_none()
        finally:
            session.close()
        if ver is None:
            add("dataset", False, "dataset version no longer available")
        else:
            try:
                elig = eligibility.check_eligibility(ver, run.partition)
            except Exception as e:  # pragma: no cover — defensive
                elig = {"ok": False, "blocking_errors": [{"reason": "check_failed",
                                                          "explanation": str(e)}]}
            blocking = elig.get("blocking_errors") or []
            add("dataset_eligible", elig.get("ok", False) and not blocking,
                f"partition={run.partition}: "
                + ("; ".join(str(b.get("reason")) for b in blocking[:5])
                   or "eligibility OK"))
            iso = elig.get("information") or []
            for entry in iso[:3]:
                add("dataset_info", True, str(entry.get("explanation", "")),
                    blocking=False)

        # model availability + preparation feasibility
        try:
            models = json.loads(run.models or "[]")
        except ValueError:
            models = []
        known = {m.get("model_id") for m in models if isinstance(m, dict)}
        cfg_models = (json.loads(run.config or "{}").get("models") or []) \
            if run.config else []
        for cm in cfg_models:
            mid = cm.get("model_id", "?")
            m = next((x for x in models if x.get("model_id") == mid), None)
            if m is None:
                add(f"model:{mid}", False, "model no longer discoverable")
                continue
            if m.get("needs_prepare_export"):
                ck = m.get("source_checkpoint") or ""
                add(f"model:{mid}", bool(ck) and Path(ck).is_file(),
                    f"checkpoint-only model, prepare-export source: {ck or 'missing'}")
            else:
                paths = m.get("inference_artifact_paths") or {}
                ok = all(Path(p).is_file() and Path(p).stat().st_size > 0
                         for p in paths.values() if p)
                add(f"model:{mid}", ok,
                    f"inference artifacts: {len(paths)} path(s) @ {m.get('inference_artifact_paths', {}).get('inference_json', '?')}")
        if run.baseline_model_id and run.baseline_model_id not in known:
            add("baseline", False,
                f"baseline_model_id {run.baseline_model_id!r} not in selection")

        # contamination / independence (spec §8)
        if ver is not None and models:
            try:
                cont = {c["model_id"]: c for c in models_registry.contamination_report(
                    session, self.settings,
                    models_registry.discover_models(session, self.settings),
                    run.dataset_id, run.dataset_version)}
            except Exception as e:  # pragma: no cover
                cont = {}
                add("contamination", False, f"contamination check failed: {e}")
            for mid in sorted(known):
                c = cont.get(mid) or {}
                add(f"contamination:{mid}", not c.get("contaminated", False),
                    f"independence={c.get('independence', 'unknown')}",
                    blocking=bool(c.get("contaminated", False)))

        # held-out test authorization (spec §16)
        if run.partition == "test":
            try:
                auth = json.loads(run.authorization or "{}")
            except ValueError:
                auth = {}
            add("test_authorization",
                bool(auth.get("authorized")) and bool(str(auth.get("note", "")).strip()),
                "explicit authorization + note required for held-out test partition")

        ok = all(c["ok"] for c in checks if c["blocking"])
        return {"ok": ok, "checks": checks, "generated_utc": _utcnow().isoformat()}

    # ----------------------------------------------------------- execute

    def _execute(self, run_id: str) -> None:
        session = self.session_factory()
        try:
            run = session.scalars(
                select(EvaluationRun).where(
                    EvaluationRun.run_id == run_id)).one_or_none()
            if run is None:
                return
            run_pk = run.id
            if run.cancel_requested:
                self._finalize_status(session, run, "cancelled",
                                      error="cancelled before start")
                return
            run.status = "preflight"
            run.progress_message = "preflight"
            session.commit()

            report = self.preflight(run)
            self._write_json(Path(run.run_dir) / "preflight.json", report)
            if not report["ok"]:
                detail = "; ".join(
                    c["detail"] for c in report["checks"]
                    if not c["ok"] and c["blocking"])
                self._finalize_status(session, run, "blocked",
                                      error=f"preflight blocked: {detail[:1500]}")
                return

            run_dir = Path(run.run_dir)
            # --- prepare inference models (subprocess export, cached)
            try:
                cfg_dict = json.loads(run.config or "{}")
                models = json.loads(run.models or "[]")
            except ValueError:
                self._finalize_status(session, run, "failed",
                                      error="run config/models unreadable")
                return
            prep_reports = []
            for m in models:
                prep = prepare.ensure_inference_model(self.settings, m)
                prep_reports.append(prep)
                if prep.get("status") != "ok":
                    self._write_json(run_dir / "prepare_report.json", prep_reports)
                    self._finalize_status(
                        session, run, "failed",
                        error=f"prepare failed: {prep.get('error', '?')[:800]}")
                    return
                m["inference_dir"] = prep["inference_dir"]
            self._write_json(run_dir / "prepare_report.json", prep_reports)
            session.commit()

            # --- GPU lock: shared with training and OCR annotation (§25)
            acquired, existing = self.gpu_lock.acquire(run.run_id)
            if not acquired:
                self._finalize_status(
                    session, run, "failed",
                    error=(f"GPU lock held by {existing.get('owner')} "
                           f"(pid {existing.get('pid')})"))
                return

            # --- frozen worker config (written at launch, from DB config)
            worker_cfg = self._build_worker_config(run, cfg_dict, models)
            self._write_json(run_dir / "eval_config.json", worker_cfg)

            session.add(EvaluationEvent(
                run_id=run_pk, level="info",
                message="launching phase06_eval_worker.py"))
            session.commit()

            cmd = [
                self.settings.training_python,
                str(self.worker_script),
                "--config", str(run_dir / "eval_config.json"),
            ]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            log_path = run_dir / "evaluation.log"
            started = time.time()
            logf = open(log_path, "w", encoding="utf-8", errors="replace")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(APP_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except OSError as e:
                logf.close()
                self.gpu_lock.release(run.run_id)
                self._finalize_status(session, run, "failed",
                                      error=f"launch: {e}")
                return

            with self._state_lock:
                self._procs[run.run_id] = proc
            run.status = "queued"
            run.started_at = _utcnow()
            run.process_info = json.dumps(
                {"pid": proc.pid, "command": cmd,
                 "python": self.settings.training_python,
                 "cwd": str(APP_ROOT), "started_utc": started},
                ensure_ascii=False)
            session.add(EvaluationEvent(
                run_id=run_pk, level="info",
                message=f"subprocess started (pid {proc.pid})"))
            session.commit()

            pump_state = _PumpState()
            pump = threading.Thread(
                target=self._pump,
                args=(proc, logf, run_pk, pump_state),
                name=f"eval-pump-{run.run_id}",
                daemon=True)
            pump.start()

            exit_code = self._wait_and_poll(session, run_pk, run_dir, proc,
                                            started)
            pump.join(timeout=30)

            with self._state_lock:
                self._procs.pop(run.run_id, None)
            with self._state_lock:
                self._timers.pop(run.run_id, None)
            self.gpu_lock.release(run.run_id)

            run = session.get(EvaluationRun, run_pk)
            session.refresh(run)  # cancel_requested/progress committed elsewhere
            run.duration_s = round(time.time() - started, 1)
            cancelled = bool(run.cancel_requested)
            if cancelled or exit_code == 130:
                self._finalize_status(session, run, "cancelled",
                                      error="cancelled by user",
                                      exit_code=exit_code)
                return
            report_path = run_dir / "evaluation_report.json"
            if exit_code == 0 and report_path.is_file():
                try:
                    summary = json.loads(report_path.read_text(encoding="utf-8"))
                except ValueError:
                    self._finalize_status(
                        session, run, "failed",
                        error="evaluation_report.json unreadable")
                    return
                run.metrics_summary = json.dumps(summary, ensure_ascii=False)
                session.commit()
                if not summary.get("complete", False):
                    session.add(EvaluationEvent(
                        run_id=run_pk, level="warn",
                        message="completed with warnings (complete=false); "
                                "see run warnings"))
                    session.commit()
                self._finalize_status(session, run, "completed",
                                      exit_code=exit_code)
            else:
                tail = self._error_tail(log_path)
                self._finalize_status(
                    session, run, "failed",
                    error=f"worker exit code {exit_code}: {tail[:1500]}",
                    exit_code=exit_code)
        finally:
            session.close()

    def _build_worker_config(self, run: EvaluationRun, cfg_dict: dict,
                             models: list[dict]) -> dict:
        """Assemble the worker's eval_config.json from the frozen DB config."""
        session = self.session_factory()
        try:
            ver = session.scalars(
                select(DatasetVersion).where(
                    DatasetVersion.dataset_id == run.dataset_id,
                    DatasetVersion.version_label == run.dataset_version,
                )
            ).one_or_none()
        finally:
            session.close()
        if ver is None:
            raise OrchestratorError("dataset version disappeared before launch")
        version_dir = Path(ver.dataset_dir)
        det_dir = version_dir / "det"
        model_entries = []
        for m in models:
            inf_dir = Path(m.get("inference_dir") or "")
            model_entries.append({
                "model_id": m["model_id"],
                "inference_dir": str(inf_dir),
                "model_file": "inference.json",
                "params_file": "inference.pdiparams",
                "test_only": bool(m.get("test_only", False)),
                "name": m.get("name") or m.get("model_id"),
                "kind": m.get("kind", ""),
                "provenance": {
                    "training_run_id": m.get("training_run_id"),
                    "training_dataset_id": m.get("training_dataset_id"),
                    "training_dataset_version": m.get("training_dataset_version"),
                    "source_sha256": m.get("source_sha256", ""),
                },
                "config": m.get("config") or {},
            })
        return {
            "run_id": run.run_id,
            "repo": str(self.settings.training_repo_path),
            "run_dir": run.run_dir,
            "mode": run.mode,
            "baseline_model_id": run.baseline_model_id,
            "dataset": {
                "dataset_id": run.dataset_id,
                "version": run.dataset_version,
                "partition": run.partition,
                "version_dir": str(version_dir),
                "images_dir": str(det_dir / "images"),
            },
            "models": model_entries,
            "inference": {
                k: cfg_dict.get(k) for k in (
                    "resolution", "resize_policy", "box_type", "thresh",
                    "box_thresh", "unclip_ratio", "warmup")
            } | {"use_gpu": True, "device_id": 0, "max_side_limit": 4000},
            "repeats": cfg_dict.get("repeats", 1),
            "diag_thresholds": cfg_dict.get("diag_thresholds") or {},
            "text_size_bins": cfg_dict.get("text_size_bins")
                              or list(contracts.DEFAULT_TEXT_SIZE_BINS),
            "resolution_benchmark": cfg_dict.get("resolution_benchmark")
                                    or {"enabled": False, "candidates": []},
            "performance_repeats": cfg_dict.get("performance_repeats", 1),
            "category_filters": cfg_dict.get("category_filters") or [],
            "seed": cfg_dict.get("seed", 20261230),
            "context_padding": 96,
            "sheet_cell_width": 320,
            "sheet_cols": 4,
            "sheet_per_page": 12,
            "test_authorization": cfg_dict.get("test_authorization") or {},
        }

    def _wait_and_poll(self, session, run_pk: str, run_dir: Path,
                       proc: subprocess.Popen, started: float) -> int:
        """Wait for the worker, mirroring progress.json into the DB."""
        while True:
            code = proc.poll()
            if code is not None:
                return code
            self._poll_progress(session, run_pk, run_dir)
            if self._stop.is_set():
                # Shutdown while running: leave the CANCEL flag for restart.
                (run_dir / "CANCEL").write_text("backend shutdown\n",
                                                encoding="utf-8")
            time.sleep(1.0)

    def _poll_progress(self, session, run_pk: str, run_dir: Path) -> None:
        try:
            prog = json.loads((run_dir / "progress.json")
                              .read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        stage = str(prog.get("stage") or "")
        run = session.get(EvaluationRun, run_pk)
        if run is None:
            return
        changed = False
        if stage in WORKER_STAGES and run.status != stage:
            run.status = stage
            changed = True
        for db_col, key in (("current_model", "current_model"),
                            ("progress_message", "message")):
            val = prog.get(key)
            if val is not None and getattr(run, db_col) != val:
                setattr(run, db_col, str(val)[:2000])
                changed = True
        for col in ("processed", "total", "failed"):
            db_col = f"{col}_images"
            val = prog.get(col)
            if isinstance(val, int) and getattr(run, db_col) != val:
                setattr(run, db_col, val)
                changed = True
        if changed:
            session.commit()
            if stage in WORKER_STAGES:
                session.add(EvaluationEvent(
                    run_id=run_pk, level="info",
                    message=f"stage: {stage} — "
                            f"{prog.get('message', '')}"[:300]))
                session.commit()

    def _pump(self, proc: subprocess.Popen, logf, run_pk: str,
              state: "_PumpState") -> None:
        """Stream worker stdout to evaluation.log (own session)."""
        try:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        parsed = json.loads(s)
                    except ValueError:
                        continue
                    verdict = parsed.get("verdict")
                    if verdict:
                        state.last_stage = str(verdict)
        except (OSError, ValueError):  # pragma: no cover
            pass
        finally:
            try:
                logf.close()
            except OSError:
                pass

    # ------------------------------------------------------------ cancel

    def cancel(self, run_id: str) -> dict:
        run = self._require_run(run_id)
        if run.status in contracts.FINAL_STATES:
            raise OrchestratorError(
                f"run already {run.status}; cannot cancel")
        session = self.session_factory()
        try:
            row = session.get(EvaluationRun, run.id)
            row.cancel_requested = True
            session.add(EvaluationEvent(
                run_id=row.id, level="warn", message="cancel requested"))
            session.commit()
        finally:
            session.close()
        with self._state_lock:
            proc = self._procs.get(run.run_id)
        if proc is not None and proc.poll() is None:
            (Path(run.run_dir) / "CANCEL").write_text(
                "cancelled by user\n", encoding="utf-8")
            session = self.session_factory()
            try:
                row = session.get(EvaluationRun, run.id)
                row.status = "cancelling"
                session.commit()
            finally:
                session.close()
            timer = threading.Timer(CANCEL_GRACE_S, self._force_kill,
                                    args=(run.run_id,))
            timer.daemon = True
            with self._state_lock:
                self._timers[run.run_id] = timer
            timer.start()
        return self.run_summary(self._require_run(run_id))

    def _force_kill(self, run_id: str) -> None:
        with self._state_lock:
            proc = self._procs.get(run_id)
            self._timers.pop(run_id, None)
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    # -------------------------------------------------------- finalize

    def _finalize_status(self, session, run: EvaluationRun, status: str,
                         error: str | None = None,
                         exit_code: int | None = None) -> None:
        run.status = status
        if error:
            run.error = error[:4000]
        if status in contracts.FINAL_STATES:
            run.finished_at = _utcnow()
        level = "error" if status == "failed" else (
            "warn" if status == "cancelled" else "info")
        session.add(EvaluationEvent(
            run_id=run.id, level=level,
            message=f"status → {status}"
                    + (f" (exit {exit_code})" if exit_code is not None else "")
                    + (f": {error[:200]}" if error else "")))
        session.commit()

    def _finalize_error(self, run_id: str, message: str) -> None:
        session = self.session_factory()
        try:
            run = session.scalars(
                select(EvaluationRun).where(
                    EvaluationRun.run_id == run_id)).one_or_none()
            if run is not None and run.status not in contracts.FINAL_STATES:
                self._finalize_status(session, run, "failed", error=message)
        finally:
            session.close()

    # ---------------------------------------------- results & artifacts

    def run_metrics(self, run_id: str) -> dict:
        """Official metrics summary (copied from evaluation_report.json)."""
        run = self._require_run(run_id)
        if run.metrics_summary:
            try:
                return json.loads(run.metrics_summary)
            except ValueError:
                pass
        # Fallback: live-read the artifact (e.g. run finished but DB not yet
        # updated) — still the worker's official output, never recomputed.
        try:
            return json.loads(
                (Path(run.run_dir) / "evaluation_report.json")
                .read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def run_images(self, run_id: str, model_id: str = "") -> list[dict]:
        """Per-image results + overlay paths for the UI gallery."""
        run = self._require_run(run_id)
        run_dir = Path(run.run_dir)
        out: list[dict] = []
        for m in self._model_dirs(run):
            if model_id and m["model_id"] != model_id:
                continue
            try:
                per_image = json.loads(
                    (run_dir / "models" / m["dir_name"] / "per_image_metrics.json")
                    .read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ovl_root = run_dir / "models" / m["dir_name"] / "overlays"
            for entry in per_image:
                iid = str(entry.get("image_id", ""))
                stem = Path(iid).stem
                overlays = sorted(
                    f"models/{m['dir_name']}/overlays/{stem}/{p.name}"
                    for p in (ovl_root / stem).glob("*.png")
                    if p.is_file()
                ) if (ovl_root / stem).is_dir() else []
                out.append({
                    "model_id": m["model_id"],
                    "image_id": iid,
                    "official": entry.get("official"),
                    "adapter": entry.get("adapter"),
                    "overlays": overlays,
                })
        return out

    def run_errors(self, run_id: str, model_id: str = "",
                   image_id: str = "", category: str = "") -> list[dict]:
        """Error registry entries (human-review queue, spec §23)."""
        run = self._require_run(run_id)
        run_dir = Path(run.run_dir)
        out: list[dict] = []
        for m in self._model_dirs(run):
            if model_id and m["model_id"] != model_id:
                continue
            try:
                entries = json.loads(
                    (run_dir / "models" / m["dir_name"] / "error_registry.json")
                    .read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for e in entries:
                if image_id and e.get("image_id") != image_id:
                    continue
                if category and category not in (e.get("categories") or []):
                    continue
                out.append({**e, "model_id": m["model_id"],
                            "dir_name": m["dir_name"]})
                if len(out) >= ERRORS_CAP:
                    return out
        return out

    def review_error(self, run_id: str, model_id: str, error_id: str,
                     labels: list[str], note: str = "") -> dict:
        """Record a human review verdict on one registry error (never mutates
        dataset/images; review metadata only, spec §23)."""
        bad = [l for l in labels if l not in contracts.FP_REVIEW_TAXONOMY]
        if bad:
            raise OrchestratorError(
                f"unknown review label(s): {', '.join(bad)}; allowed: "
                f"{', '.join(contracts.FP_REVIEW_TAXONOMY)}")
        run = self._require_run(run_id)
        run_dir = Path(run.run_dir)
        dir_name = contracts.model_dir_name(model_id)
        path = run_dir / "models" / dir_name / "error_registry.json"
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise OrchestratorError(f"error registry unreadable: {e}") from e
        target = next((e for e in entries if e.get("error_id") == error_id), None)
        if target is None:
            raise OrchestratorError(f"error_id not found: {error_id}")
        history = list(target.get("review_history") or [])
        history.append({"ts": _utcnow().isoformat(timespec="seconds"),
                        "labels": list(labels), "note": note})
        target["review_status"] = "reviewed" if labels else "pending"
        target["review_labels"] = list(labels)
        target["review_note"] = note
        target["review_history"] = history
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)
        session = self.session_factory()
        try:
            row = session.scalars(
                select(EvaluationRun).where(
                    EvaluationRun.run_id == run_id)).one_or_none()
            if row is not None:
                session.add(EvaluationEvent(
                    run_id=row.id, level="info",
                    message=f"review {error_id}: labels={labels or '—'} "
                            f"note={note[:120] or '—'}"))
                session.commit()
        finally:
            session.close()
        return target

    def export_hard_cases(self, run_id: str, fmt: str = "json") -> dict:
        """Export the hard-case queue (spec §23) as json/csv under exports/."""
        if fmt not in ("json", "csv"):
            raise OrchestratorError("format must be json|csv")
        run = self._require_run(run_id)
        run_dir = Path(run.run_dir)
        try:
            cases = json.loads((run_dir / "hard_cases.json")
                               .read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise OrchestratorError(
                f"hard_cases.json not available: {e}") from e
        exports = run_dir / "exports"
        exports.mkdir(exist_ok=True)
        cases_list = cases.get("cases", []) if isinstance(cases, dict) else cases
        if fmt == "json":
            path = exports / "hard_cases.json"
            path.write_text(json.dumps(cases, indent=2, ensure_ascii=False),
                            encoding="utf-8")
        else:
            path = exports / "hard_cases.csv"
            cols = ["priority", "category", "image_id", "model_ids",
                    "gt_index", "review_status"]
            lines = [",".join(cols)]
            for c in cases_list:
                row = [str(c.get(k, "")) for k in cols[:5]]
                row.append(str(c.get("review_status", "pending")))
                row[3] = ";".join(c.get("model_ids") or [])
                lines.append(",".join(
                    '"' + x.replace('"', '""') + '"' for x in row))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"run_id": run_id, "path": str(path), "count": len(cases_list),
                "relative": f"exports/{path.name}"}

    def run_artifacts(self, run_id: str) -> list[dict]:
        """Bounded, sorted file inventory of the run directory."""
        run = self._require_run(run_id)
        root = Path(run.run_dir)
        out: list[dict] = []
        if not root.is_dir():
            return out
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                p = Path(dirpath) / name
                try:
                    size = p.stat().st_size
                except OSError:
                    size = 0
                out.append({"path": p.relative_to(root).as_posix(),
                            "size": size})
                if len(out) >= ARTIFACT_CAP:
                    return out
        return out

    def run_file(self, run_id: str, rel_path: str) -> Path:
        """Resolve a run-relative file path with a traversal guard."""
        run = self._require_run(run_id)
        root = Path(run.run_dir).resolve()
        target = (root / rel_path).resolve()
        if target != root and root not in target.parents:
            raise OrchestratorError("path escapes run directory")
        if not target.is_file():
            raise OrchestratorError(f"file not found: {rel_path}")
        return target

    def open_folder(self, run_id: str) -> dict:
        run = self._require_run(run_id)
        root = Path(run.run_dir)
        if not root.is_dir():
            raise OrchestratorError("run directory does not exist")
        if os.name != "nt":
            raise OrchestratorError("open_folder is only supported on Windows")
        subprocess.Popen(["explorer", str(root)])
        return {"run_id": run_id, "opened": str(root)}

    def compare_runs(self, run_id: str, other_id: str) -> dict:
        a = self._require_run(run_id)
        b = self._require_run(other_id)
        sa, sb = self.run_summary(a), self.run_summary(b)
        ma, mb = self.run_metrics(run_id), self.run_metrics(other_id)
        compatible = bool(
            sa["dataset_id"] == sb["dataset_id"]
            and sa["dataset_version"] == sb["dataset_version"]
            and sa["partition"] == sb["partition"]
            and sa["status"] == "completed" == sb["status"])
        notes = []
        if sa["dataset_id"] != sb["dataset_id"]:
            notes.append("different datasets")
        if sa["dataset_version"] != sb["dataset_version"]:
            notes.append("different dataset versions")
        if sa["partition"] != sb["partition"]:
            notes.append("different partitions")
        if not (sa["status"] == sb["status"] == "completed"):
            notes.append("runs are not both completed")
        return {
            "runs": [sa, sb],
            "metrics": [ma, mb],
            "compatible": compatible,
            "notes": notes,
            "same_config_hash": sa["config_hash"] == sb["config_hash"],
        }

    # ------------------------------------------------------------ helpers

    def _model_dirs(self, run: EvaluationRun) -> list[dict]:
        try:
            models = json.loads(run.models or "[]")
        except ValueError:
            models = []
        return [{"model_id": m.get("model_id", "?"),
                 "dir_name": contracts.model_dir_name(m.get("model_id", "?"))}
                for m in models if isinstance(m, dict)]

    @staticmethod
    def _write_json(path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                  default=str),
                       encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _error_tail(log_path: Path, n: int = 15) -> str:
        try:
            lines = log_path.read_text(encoding="utf-8",
                                       errors="replace").splitlines()
        except OSError:
            return "(no log)"
        return "\n".join(lines[-n:])


def _config_validation_errors(run: EvaluationRun) -> list[str]:
    """Re-validate the frozen config stored on the run row."""
    try:
        cfg_dict = json.loads(run.config or "{}")
    except ValueError:
        return ["config unreadable"]
    if not cfg_dict:
        return ["config missing"]
    fields = contracts.EvalConfig.__dataclass_fields__
    kwargs = {k: v for k, v in cfg_dict.items() if k in fields}
    kwargs["models"] = [
        contracts.ModelSelection(model_id=str(m.get("model_id", "")),
                                 config=dict(m.get("config") or {}))
        for m in (cfg_dict.get("models") or []) if isinstance(m, dict)
    ]
    return contracts.config_errors(contracts.EvalConfig(**kwargs))