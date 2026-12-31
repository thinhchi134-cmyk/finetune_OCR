"""Phase 05C — training orchestration.

Owns the full lifecycle of a fine-tuning run:

    created → queued → running → completed | failed | cancelled

Design rules (spec reconstruction, see docs/DECISIONS.md):

* The backend NEVER imports paddle. Training runs as an isolated subprocess:
  ``<training_python> <repo>/tools/train.py -c <run_dir>/config_run.yml``
  with ``cwd=<repo>`` (the pinned official clone), ``stdin=DEVNULL`` and
  ``PYTHONIOENCODING=utf-8``.
* Only ONE run may hold the GPU at a time (``gpulock.GpuLock``).
* Log lines are streamed verbatim to ``<run_dir>/train.log`` and parsed with
  ``logparser`` — metrics are reported ONLY as they appear in the official
  log; nothing is fabricated.
* ``kind="smoke"`` runs use the synthetic TEST-ONLY dataset and are always
  ``test_only=True``; they are never export candidates for production.
* ``kind="real"`` runs are blocked (safety gate) unless they reference a
  published, validation-clean dataset version AND carry an explicit user
  authorization record (``authorized``, ``note``,
  ``geometry_review_confirmed``).
* On backend restart, runs stuck in ``queued``/``running`` are recovered to
  ``failed`` ("interrupted"); ``created`` runs stay startable.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from ..config import Settings
from ..database.models import DatasetVersion, TrainingEvent, TrainingRun
from . import base_models, config_gen, environment, gpulock, logparser, synthetic
from .config_gen import ALLOWED_OVERRIDES, REC_ONLY_OVERRIDES, ConfigGenError
from .runs import create_run_dir, new_run_id

#: Terminal states.
FINAL_STATES = {"completed", "failed", "cancelled"}


def resume_override_for(checkpoint_path: str) -> dict:
    """Select the official PaddleOCR resume mechanism for one checkpoint.

    ``load_model`` (PaddleOCR ``ppocr/utils/save_load.py:66-196``) treats
    ``Global.checkpoints`` and ``Global.pretrained_model`` as mutually
    exclusive branches:

    * ``Global.checkpoints = <prefix>`` (no ``.pdparams`` suffix) restores the
      weights **and** the optimizer state (``<prefix>.pdopt``) **and** the
      epoch counter (``<prefix>.states``) — a true full resume;
    * ``Global.pretrained_model = <prefix>.pdparams`` only initializes the
      weights ("continue from weights").

    Returns ``{"kind": "full" | "weights_only", "override": {...},
    "detail": str}`` (Phase 06F item 3).
    """
    p = Path(checkpoint_path)
    prefix = str(p)[: -len(".pdparams")] if p.name.endswith(".pdparams") else str(p)
    has_opt = Path(prefix + ".pdopt").is_file()
    has_states = Path(prefix + ".states").is_file()
    if has_opt or has_states:
        return {
            "kind": "full",
            "override": {"Global.checkpoints": prefix},
            "detail": f"official full resume (optimizer={has_opt}, epoch={has_states})",
        }
    return {
        "kind": "weights_only",
        "override": {"Global.pretrained_model": str(p)},
        "detail": "no .pdopt/.states siblings — weights-only initialization",
    }

#: Default knobs for synthetic smoke runs (validated 05B configuration).
SMOKE_DEFAULT_OVERRIDES: dict = {
    "Global.epoch_num": 1,
    "Global.save_epoch_step": 1,
    "Global.eval_batch_step": [0, 2],
    "Global.print_batch_step": 1,
    "Global.distributed": False,
    "Global.use_gpu": True,
    "Global.debug": False,
    "Train.loader.batch_size_per_card": 1,
    "Train.loader.num_workers": 0,
}

#: Safe batch size for 640×640 det training on an 8 GB GPU (05B evidence:
#: batch 4 peaked at 7872 MiB with 167 MiB free; batch ≤2 is the safe zone).
SAFE_BATCH_8GB = 2

DISK_MIN_FREE_BYTES = 3 * 1024**3  # 3 GiB

_METRICS_HISTORY_CAP = 100


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class OrchestratorError(ValueError):
    """User-facing error (bad input, blocked gate, invalid state)."""


class TrainingOrchestrator:
    def __init__(self, settings: Settings, session_factory) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.gpu_lock = gpulock.GpuLock(
            settings.training_runs_dir / ".gpu_lock"
        )
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._loop_thread: threading.Thread | None = None
        self._env_cache: tuple[float, dict] | None = None

    # ------------------------------------------------------------- service

    def start(self) -> None:
        self._recover_stale_runs()
        self._loop_thread = threading.Thread(
            target=self._safe_loop, name="training-orchestrator", daemon=True
        )
        self._loop_thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._queue.put(None)
        with self._state_lock:
            procs = dict(self._procs)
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
                select(TrainingRun).where(
                    TrainingRun.status.in_(["queued", "running"])
                )
            ).all()
            for run in runs:
                run.status = "failed"
                run.error = "interrupted by backend restart"
                run.finished_at = _utcnow()
                session.add(
                    TrainingEvent(
                        run_id=run.id,
                        level="error",
                        message="recovery: run interrupted by backend restart",
                    )
                )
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
        if (
            not force
            and self._env_cache
            and now - self._env_cache[0] < max_age_s
        ):
            return self._env_cache[1]
        report = environment.collect_environment(self.settings)
        self._env_cache = (now, report)
        return report

    def list_runs(self) -> list[dict]:
        session = self.session_factory()
        try:
            runs = session.scalars(
                select(TrainingRun).order_by(TrainingRun.created_at.desc())
            ).all()
            return [self.run_summary(r) for r in runs]
        finally:
            session.close()

    def get_run(self, run_id: str) -> TrainingRun | None:
        session = self.session_factory()
        try:
            run = session.scalars(
                select(TrainingRun).where(
                    (TrainingRun.run_id == run_id) | (TrainingRun.id == run_id)
                )
            ).first()
            if run is not None:
                session.expunge(run)
            return run
        finally:
            session.close()

    def run_detail(self, run_id: str) -> dict:
        """Full parsed view of one run (summary + JSON columns + events)."""
        run = self._require_run(run_id)
        detail = self.run_summary(run)

        def _j(col: str, default):
            try:
                return json.loads(getattr(run, col) or "") or default
            except ValueError:
                return default

        detail.update(
            {
                "overrides": _j("overrides", {}),
                "config_info": _j("config_info", {}),
                "process_info": _j("process_info", {}),
                "metrics_latest": _j("metrics_latest", {}),
                "metrics_history": _j("metrics_history", []),
                "best_checkpoint": _j("best_checkpoint", {}),
                "checkpoints": _j("checkpoints", []),
                "gpu_stats": _j("gpu_stats", {}),
                "authorization": _j("authorization", {}),
                "export_info": _j("export_info", {}),
                "base_model_path": run.base_model_path,
                "base_model_sha256": run.base_model_sha256,
            }
        )
        # Whether resuming FROM this run would use the official full-resume
        # mechanism (checkpoint has .pdopt/.states siblings), else the run only
        # supports "continue from weights" (Phase 06F item 3).
        detail["full_resume_supported"] = any(
            resume_override_for(c["path"])["kind"] == "full"
            for c in detail["checkpoints"] if c.get("path")
        )
        detail["events"] = self.run_events(run.run_id, limit=50)
        return detail

    def dataset_options(self) -> list[dict]:
        """Published dataset versions usable for real runs, with DET counts."""
        session = self.session_factory()
        try:
            versions = session.scalars(
                select(DatasetVersion).order_by(DatasetVersion.created_at.desc())
            ).all()
            out = []
            for v in versions:
                det = Path(v.dataset_dir) / "det"
                train_p, val_p = det / "train.txt", det / "val.txt"
                rec = Path(v.dataset_dir) / "rec"
                rtrain_p, rval_p = rec / "train.txt", rec / "val.txt"
                rdict_p = rec / "character_dictionary.txt"
                blocking = []
                try:
                    report = json.loads(Path(v.dataset_dir, "validation_report.json")
                                         .read_text(encoding="utf-8"))
                    blocking = report.get("blocking_errors") or []
                except (OSError, ValueError):
                    blocking = ["validation_report.json missing or unreadable"]
                usable = (
                    train_p.is_file()
                    and train_p.stat().st_size > 0
                    and val_p.is_file()
                    and val_p.stat().st_size > 0
                    and not blocking
                )
                out.append(
                    {
                        "dataset_id": v.dataset_id,
                        "version_label": v.version_label,
                        "dataset_dir": v.dataset_dir,
                        "label_format_version": v.label_format_version,
                        "model_family": v.model_family,
                        "created_at": v.created_at.isoformat() if v.created_at else "",
                        "det_train_lines": _count_lines(train_p),
                        "det_val_lines": _count_lines(val_p),
                        # Phase 06 B2 — rec counts for display; usability of
                        # a version is still gated on det labels + clean
                        # validation (every export writes both splits).
                        "rec_train_lines": _count_lines(rtrain_p),
                        "rec_val_lines": _count_lines(rval_p),
                        "rec_dict_ok": rdict_p.is_file(),
                        "blocking_errors": len(blocking),
                        "usable_for_training": usable,
                    }
                )
            return out
        finally:
            session.close()

    def logs_tail(self, run_id: str, offset: int = 0, limit: int = 200) -> dict:
        run = self._require_run(run_id)
        log_path = Path(run.run_dir) / "train.log"
        lines: list[str] = []
        if log_path.is_file():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = lines[offset : offset + limit]
        return {
            "run_id": run.run_id,
            "lines": chunk,
            "next_offset": offset + len(chunk),
            "total_lines": len(lines),
            "eof": offset + len(chunk) >= len(lines),
        }

    def run_events(self, run_id: str, limit: int = 100) -> list[dict]:
        run = self._require_run(run_id)
        session = self.session_factory()
        try:
            events = session.scalars(
                select(TrainingEvent)
                .where(TrainingEvent.run_id == run.id)
                .order_by(TrainingEvent.ts.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "level": e.level,
                    "message": e.message,
                    "ts": e.ts.isoformat() if e.ts else "",
                }
                for e in reversed(list(events))
            ]
        finally:
            session.close()

    # ----------------------------------------------------------- creation

    def create_run(
        self,
        *,
        kind: str,
        overrides: dict | None = None,
        dataset_id: str = "",
        dataset_version: str = "",
        authorization: dict | None = None,
        base_model_index: int = 0,
        resumed_from: str = "",
        task: str = "det",
    ) -> TrainingRun:
        if kind not in ("smoke", "real"):
            raise OrchestratorError(f"kind must be 'smoke' or 'real', got {kind!r}")
        if task not in ("det", "rec"):
            raise OrchestratorError(f"task must be 'det' or 'rec', got {task!r}")
        if kind == "smoke" and task == "rec":
            raise OrchestratorError(
                "rec smoke runs are not supported: the synthetic dataset "
                "generator produces det data only (Phase 06 B2 MVP)"
            )
        overrides = dict(overrides or {})
        unknown = [k for k in overrides if k not in ALLOWED_OVERRIDES]
        if unknown:
            raise OrchestratorError(
                "override keys not allowed (architecture/loss/optimizer/"
                f"transforms are official and fixed): {sorted(unknown)}"
            )
        if task != "rec":
            rec_only = [k for k in overrides if k in REC_ONLY_OVERRIDES]
            if rec_only:
                raise OrchestratorError(
                    f"override keys not applicable to det runs: {sorted(rec_only)}"
                )
        if kind == "smoke":
            merged = dict(SMOKE_DEFAULT_OVERRIDES)
            merged.update(overrides)
            overrides = merged

        refs = base_models.refs_for_task(task)
        if not (0 <= base_model_index < len(refs)):
            raise OrchestratorError(
                f"base_model_index out of range for task {task}: {base_model_index}"
            )
        base_ref = refs[base_model_index]

        auth_record: dict = {}
        if kind == "real":
            if not dataset_id or not dataset_version:
                raise OrchestratorError(
                    "real runs require dataset_id + dataset_version (a published, "
                    "validation-clean export)"
                )
            auth_record = _validate_authorization(authorization)

        resume_ckpt = ""
        resume_sel: dict = {}
        if resumed_from:
            old = self.get_run(resumed_from)
            if old is None:
                raise OrchestratorError(f"run to resume not found: {resumed_from}")
            if old.status not in FINAL_STATES:
                raise OrchestratorError("run to resume is still active")
            ck = old.best_checkpoint and json.loads(old.best_checkpoint) or {}
            resume_ckpt = ck.get("path") or ""
            if not resume_ckpt or not Path(resume_ckpt).is_file():
                latest = Path(old.run_dir) / "output" / "latest.pdparams"
                if latest.is_file():
                    resume_ckpt = str(latest)
            if not resume_ckpt:
                raise OrchestratorError(
                    "no checkpoint available to resume from (latest.pdparams missing)"
                )
            resume_sel = resume_override_for(resume_ckpt)

        # Unique run directory (timestamp + random suffix on collision).
        run_dir: Path | None = None
        run_id = ""
        for _ in range(5):
            candidate = (
                f"{new_run_id('smoke' if kind == 'smoke' else 'run')}"
                f"_{uuid.uuid4().hex[:6]}"
            )
            try:
                run_dir = create_run_dir(self.settings, candidate)
                run_id = candidate
                break
            except Exception:
                run_dir = None
        if run_dir is None:
            raise OrchestratorError("could not allocate a run directory")

        session = self.session_factory()
        try:
            run = TrainingRun(
                run_id=run_id,
                kind=kind,
                task=task,
                status="created",
                test_only=(kind == "smoke"),
                dataset_id=dataset_id if kind == "real" else "",
                dataset_version=dataset_version if kind == "real" else "",
                base_model_name=base_ref["name"],
                base_model_path=str(base_models.base_model_path(self.settings, base_ref)),
                base_model_sha256=base_ref.get("expected_sha256", ""),
                run_dir=str(run_dir),
                overrides=json.dumps(overrides, ensure_ascii=False),
                authorization=json.dumps(auth_record, ensure_ascii=False),
                resumed_from=resumed_from,
            )
            session.add(run)
            session.flush()
            session.add(
                TrainingEvent(
                    run_id=run.id,
                    level="info",
                    message=(
                        f"created kind={kind} task={task} test_only={run.test_only}"
                        + (f" resumed_from={resumed_from}" if resumed_from else "")
                    ),
                )
            )
            if resume_ckpt:
                run.config_info = json.dumps(
                    {"resume_checkpoint": resume_ckpt,
                     "resume_kind": resume_sel.get("kind", "weights_only"),
                     "resume_override": resume_sel.get("override", {})},
                    ensure_ascii=False,
                )
            session.commit()
            session.refresh(run)
            session.expunge(run)
            return run
        finally:
            session.close()

    def start_run(self, run_id: str) -> TrainingRun:
        run = self._require_run(run_id)
        if run.status != "created":
            raise OrchestratorError(
                f"run can only be started from 'created' (status={run.status})"
            )
        session = self.session_factory()
        try:
            row = session.get(TrainingRun, run.id)
            row.status = "queued"
            row.progress_message = "queued"
            session.add(
                TrainingEvent(run_id=row.id, level="info", message="queued")
            )
            session.commit()
        finally:
            session.close()
        self._queue.put(run.run_id)
        return self.get_run(run.run_id)

    def stop_run(self, run_id: str) -> dict:
        run = self._require_run(run_id)
        if run.status in FINAL_STATES:
            raise OrchestratorError(f"run already finished ({run.status})")
        session = self.session_factory()
        try:
            row = session.get(TrainingRun, run.id)
            row.cancel_requested = True
            session.add(
                TrainingEvent(
                    run_id=row.id, level="warn", message="stop requested by user"
                )
            )
            session.commit()
        finally:
            session.close()
        with self._state_lock:
            proc = self._procs.get(run.run_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            return {"run_id": run.run_id, "signalled": True}
        return {"run_id": run.run_id, "signalled": False}

    def resume_run(self, run_id: str) -> TrainingRun:
        """Create a follow-up run continuing from the old run's checkpoint."""
        old = self._require_run(run_id)
        if old.status not in FINAL_STATES:
            raise OrchestratorError("can only resume a finished run")
        new_run = self.create_run(
            kind=old.kind,
            overrides=json.loads(old.overrides or "{}"),
            dataset_id=old.dataset_id,
            dataset_version=old.dataset_version,
            authorization=json.loads(old.authorization or "{}") or None,
            resumed_from=old.run_id,
            task=old.task or "det",
        )
        return self.start_run(new_run.run_id)

    # ----------------------------------------------------------- execution

    def _execute(self, run_id: str) -> None:
        session = self.session_factory()
        try:
            run = session.scalars(
                select(TrainingRun).where(TrainingRun.run_id == run_id)
            ).one_or_none()
            if run is None:
                return
            run_pk = run.id
            if run.cancel_requested:
                self._finalize_status(session, run, "cancelled",
                                      error="cancelled before start")
                return
            run.progress_message = "preflight"
            session.commit()

            report = self.preflight(run)
            if not report["ok"]:
                detail = "; ".join(
                    c["detail"] for c in report["checks"] if not c["ok"]
                )
                self._write_json(
                    Path(run.run_dir) / "preflight.json", report
                )
                self._finalize_status(
                    session, run, "failed", error=f"preflight failed: {detail[:1500]}"
                )
                return

            run_dir = Path(run.run_dir)
            if run.kind == "smoke":
                info = synthetic.generate_synthetic_dataset(run_dir / "data" / "det")
                self._write_json(run_dir / "synthetic_dataset.json", info)
                data_dir = info["data_dir"]
                train_labels = str(run_dir / "data" / "det" / "train.txt")
                eval_labels = str(run_dir / "data" / "det" / "val.txt")
            else:
                ver = self._resolve_dataset_version(session, run)
                if ver is None:
                    self._finalize_status(
                        session, run, "failed",
                        error="dataset version no longer available",
                    )
                    return
                sub = "rec" if run.task == "rec" else "det"
                ver_root = Path(ver.dataset_dir) / sub
                data_dir = str(ver_root)
                train_labels = str(ver_root / "train.txt")
                eval_labels = str(ver_root / "val.txt")
                if run.task == "rec":
                    dict_path = ver_root / "character_dictionary.txt"
                    if not dict_path.is_file():
                        self._finalize_status(
                            session, run, "failed",
                            error=(f"rec dataset version is missing "
                                   f"character_dictionary.txt: {dict_path}"),
                        )
                        return

            overrides = self._build_overrides(run, data_dir, train_labels, eval_labels)
            try:
                cfg_info = config_gen.generate_run_config(
                    self.settings, run_dir, overrides, task=run.task or "det"
                )
            except ConfigGenError as e:
                self._finalize_status(session, run, "failed", error=f"config: {e}")
                return
            run.config_info = json.dumps(
                {**cfg_info, "preflight": report}, ensure_ascii=False, default=str
            )
            session.commit()

            acquired, existing = self.gpu_lock.acquire(run.run_id)
            if not acquired:
                self._finalize_status(
                    session, run, "failed",
                    error=(f"GPU lock held by {existing.get('owner')} "
                           f"(pid {existing.get('pid')})"),
                )
                return

            session.add(
                TrainingEvent(run_id=run_pk, level="info", message="launching train.py")
            )
            session.commit()

            repo = self.settings.training_repo_path
            cmd = [
                self.settings.training_python,
                str(repo / "tools" / "train.py"),
                "-c",
                str(run_dir / "config_run.yml"),
            ]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            log_path = run_dir / "train.log"
            started = time.time()
            logf = open(log_path, "w", encoding="utf-8", errors="replace")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(repo),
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
                self._finalize_status(session, run, "failed", error=f"launch: {e}")
                return

            with self._state_lock:
                self._procs[run.run_id] = proc
            run.status = "running"
            run.started_at = _utcnow()
            run.process_info = json.dumps(
                {
                    "pid": proc.pid,
                    "command": cmd,
                    "python": self.settings.training_python,
                    "cwd": str(repo),
                    "started_utc": started,
                },
                ensure_ascii=False,
            )
            session.add(
                TrainingEvent(
                    run_id=run_pk, level="info",
                    message=f"subprocess started (pid {proc.pid})",
                )
            )
            session.commit()

            pump_state = _PumpState()
            pump = threading.Thread(
                target=self._pump,
                args=(proc, logf, run_pk, pump_state),
                name=f"train-pump-{run.run_id}",
                daemon=True,
            )
            pump.start()
            exit_code = proc.wait()
            pump.join(timeout=30)

            with self._state_lock:
                self._procs.pop(run.run_id, None)
            self.gpu_lock.release(run.run_id)

            run = session.get(TrainingRun, run_pk)
            # Refresh: cancel_requested/metrics were committed by other
            # sessions (stop endpoint, pump thread); the identity map may
            # otherwise hold stale values.
            session.refresh(run)
            run.duration_s = round(time.time() - started, 1)
            cancelled = bool(run.cancel_requested)
            self._discover_checkpoints(session, run, pump_state)
            if cancelled:
                self._finalize_status(session, run, "cancelled",
                                      error="cancelled by user", exit_code=exit_code)
            elif exit_code == 0:
                self._write_manifest(session, run, pump_state, report, exit_code)
                self._finalize_status(session, run, "completed", exit_code=exit_code)
            else:
                tail = self._error_tail(run_dir / "train.log")
                self._write_manifest(session, run, pump_state, report, exit_code)
                self._finalize_status(
                    session, run, "failed",
                    error=f"train.py exit code {exit_code}: {tail[:1500]}",
                    exit_code=exit_code,
                )
        finally:
            session.close()

    def _finalize_error(self, run_id: str, message: str) -> None:
        session = self.session_factory()
        try:
            run = session.scalars(
                select(TrainingRun).where(TrainingRun.run_id == run_id)
            ).one_or_none()
            if run is not None and run.status not in FINAL_STATES:
                self._finalize_status(session, run, "failed", error=message)
        finally:
            session.close()

    # -------------------------------------------------------------- pump

    def _pump(
        self,
        proc: subprocess.Popen,
        logf,
        run_pk: str,
        state: "_PumpState",
    ) -> None:
        """Stream subprocess output to train.log and parse structured events.

        Runs in its own thread with its own DB session; progress fields are
        flushed at most every 2 s, key events (best metric, checkpoint save,
        errors) immediately.
        """
        session = self.session_factory()
        last_flush = 0.0
        try:
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                parsed = logparser.parse_line(line)
                if parsed is None:
                    continue
                ptype = parsed["type"]
                if ptype == "progress":
                    state.last_progress = parsed
                    state.n_progress += 1
                    now = time.time()
                    if now - last_flush >= 2.0:
                        last_flush = now
                        self._flush_progress(session, run_pk, state)
                elif ptype == "best":
                    state.history.append(
                        {**parsed, "at_utc": _utcnow().isoformat(timespec="seconds")}
                    )
                    state.history = state.history[-_METRICS_HISTORY_CAP:]
                    state.metrics_latest = parsed
                    main = "hmean" if "hmean" in parsed else "acc"
                    self._flush_progress(session, run_pk, state, event=(
                        f"best metric {main}={parsed.get(main)} "
                        f"(best_epoch={parsed.get('best_epoch')})"
                    ))
                elif ptype == "eval":
                    state.metrics_latest = parsed
                    self._flush_progress(session, run_pk, state)
                elif ptype == "save_model":
                    state.saved_paths.append(parsed["path"])
                    self._flush_progress(
                        session, run_pk, state,
                        event=f"checkpoint saved: {parsed['path']}", level="info",
                    )
                elif ptype == "error":
                    state.last_error = parsed["message"]
                    self._flush_progress(
                        session, run_pk, state,
                        event=f"log error: {parsed['message'][:400]}", level="error",
                    )
            self._flush_progress(session, run_pk, state)
        finally:
            try:
                logf.close()
            except OSError:
                pass
            session.close()

    def _flush_progress(
        self, session, run_pk: str, state: "_PumpState",
        event: str = "", level: str = "info",
    ) -> None:
        run = session.get(TrainingRun, run_pk)
        if run is None:
            return
        p = state.last_progress or {}
        if p:
            run.epoch = p.get("epoch", run.epoch)
            run.total_epochs = p.get("total_epochs", run.total_epochs)
            run.global_step = p.get("global_step", run.global_step)
            run.lr = p.get("lr", run.lr)
            run.loss = p.get("loss", run.loss)
            run.ips = p.get("ips", run.ips)
            run.eta = p.get("eta", run.eta)
            mem = p.get("max_mem_reserved_mib")
            if mem:
                state.gpu_peak_mib = max(state.gpu_peak_mib, int(mem))
            run.progress_message = (
                f"epoch {run.epoch}/{run.total_epochs} step {run.global_step} "
                f"loss {run.loss:.4f} lr {run.lr:.2e}"
                + (f" · {state.n_progress} progress lines" if state.n_progress else "")
            )
        if state.metrics_latest:
            run.metrics_latest = json.dumps(state.metrics_latest, ensure_ascii=False)
        run.metrics_history = json.dumps(state.history, ensure_ascii=False)
        run.gpu_stats = json.dumps(
            {
                "max_mem_reserved_mib": state.gpu_peak_mib,
                "source": "train.py log (max_mem_reserved)",
                "progress_lines": state.n_progress,
            },
            ensure_ascii=False,
        )
        if event:
            session.add(TrainingEvent(run_id=run_pk, level=level, message=event))
        session.commit()

    # ------------------------------------------------------- finalization

    def _discover_checkpoints(self, session, run: TrainingRun, state: "_PumpState") -> None:
        out_dir = Path(run.run_dir) / "output"
        checkpoints = []
        if out_dir.is_dir():
            for p in sorted(out_dir.rglob("*.pdparams")):
                checkpoints.append(
                    {
                        "path": str(p),
                        "filename": p.name,
                        "rel_path": str(p.relative_to(run.run_dir)),
                        "size_bytes": p.stat().st_size,
                    }
                )
        run.checkpoints = json.dumps(checkpoints, ensure_ascii=False)

        # Main metric per task: det evaluates hmean, rec evaluates acc
        # (RecMetric main_indicator). Nothing is fabricated — only values
        # present in the log are reported.
        metric_key = "acc" if (run.task or "det") == "rec" else "hmean"
        history = state.history
        best = None
        if history:
            best = max(history, key=lambda h: h.get(metric_key, 0.0))
        best_path = ""
        for name in ("best_accuracy.pdparams", "best_model" + os.sep + "model.pdparams"):
            cand = out_dir / name
            if cand.is_file():
                best_path = str(cand)
                break
        if not best_path and (out_dir / "latest.pdparams").is_file():
            best_path = str(out_dir / "latest.pdparams")
        note = ""
        if not history:
            note = "no eval metric lines in log; falling back to latest checkpoint"
        elif best is not None and best.get(metric_key, 0.0) == 0.0:
            note = (
                f"best metric {metric_key}=0 (expected for synthetic TEST-ONLY "
                "smoke data; not a quality signal)"
                if run.test_only
                else f"best metric {metric_key}=0 on real data — investigate "
                     "before exporting"
            )
        run.best_checkpoint = json.dumps(
            {
                "path": best_path,
                "metric": metric_key,
                "value": (best or {}).get(metric_key),
                "epoch": (best or {}).get("best_epoch"),
                "note": note,
            },
            ensure_ascii=False,
        )
        session.commit()

    def _write_manifest(
        self, session, run: TrainingRun, state: "_PumpState",
        report: dict, exit_code: int | None,
    ) -> None:
        try:
            manifest = {
                "run_id": run.run_id,
                "kind": run.kind,
                "task": run.task or "det",
                "test_only": run.test_only,
                "status_at_manifest": run.status,
                "exit_code": exit_code,
                "created_at": run.created_at.isoformat() if run.created_at else "",
                "started_at": run.started_at.isoformat() if run.started_at else "",
                "finished_at_utc": _utcnow().isoformat(timespec="seconds"),
                "duration_s": run.duration_s,
                "base_model": {
                    "name": run.base_model_name,
                    "path": run.base_model_path,
                    "sha256": run.base_model_sha256,
                },
                "dataset": {
                    "dataset_id": run.dataset_id,
                    "version": run.dataset_version,
                },
                "resumed_from": run.resumed_from,
                "authorization": json.loads(run.authorization or "{}"),
                "overrides": json.loads(run.overrides or "{}"),
                "config_info": json.loads(run.config_info or "{}"),
                "preflight": report,
                "checkpoints": json.loads(run.checkpoints or "[]"),
                "best_checkpoint": json.loads(run.best_checkpoint or "{}"),
                "metrics_latest": state.metrics_latest,
                "metrics_history": state.history,
                "gpu_stats": {
                    "max_mem_reserved_mib": state.gpu_peak_mib,
                    "progress_lines": state.n_progress,
                },
                "last_error": state.last_error,
                "process_info": json.loads(run.process_info or "{}"),
            }
            self._write_json(Path(run.run_dir) / "manifest.json", manifest)
        except (OSError, ValueError):
            pass  # manifest is best-effort; DB holds the authoritative record

    def _finalize_status(
        self, session, run: TrainingRun, status: str,
        error: str = "", exit_code: int | None = None,
    ) -> None:
        run = session.get(TrainingRun, run.id) or run
        run.status = status
        if error:
            run.error = error[:4000]
        if exit_code is not None:
            run.process_info = json.dumps(
                {**json.loads(run.process_info or "{}"), "exit_code": exit_code},
                ensure_ascii=False,
            )
        if status != "queued" and run.started_at is None:
            run.started_at = _utcnow()
        run.finished_at = _utcnow()
        session.add(
            TrainingEvent(
                run_id=run.id,
                level="error" if status == "failed" else "info",
                message=f"status → {status}" + (f": {error[:300]}" if error else ""),
            )
        )
        session.commit()

    # ----------------------------------------------------------- preflight

    def preflight(self, run: TrainingRun) -> dict:
        """Blocking/warning checks before a run may launch. Never raises."""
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
            f"commit={repo.get('commit')} tag={repo.get('tag')} "
            f"base_config_exists={repo.get('base_config_exists')}")
        gpu = env.get("gpu")
        add("gpu", gpu is not None,
            (gpu["gpus"][0]["name"] if gpu and gpu.get("gpus") else "no GPU "
             "(training would fall back to CPU — not recommended)"),
            blocking=False)

        ref = base_models.BASE_MODELS[0]
        try:
            idx = 0
            for i, r in enumerate(base_models.BASE_MODELS):
                if r["name"] == run.base_model_name:
                    idx = i
                    break
            ref = base_models.BASE_MODELS[idx]
        except IndexError:
            pass
        vref = base_models.verify_base_model(self.settings, ref)
        add("base_model", vref.get("status") == "ok",
            f"{ref['name']}: {vref.get('status')} @ {vref.get('path')}")

        if run.kind == "real":
            add("authorization", _authorization_complete(
                json.loads(run.authorization or "{}")),
                "explicit user authorization + geometry review confirmation required")
            session = self.session_factory()
            try:
                ver = self._resolve_dataset_version(session, run)
            finally:
                session.close()
            if ver is None:
                add("dataset", False, "dataset version not found in database")
            else:
                sub = "rec" if run.task == "rec" else "det"
                ddir = Path(ver.dataset_dir) / sub
                train_p, val_p = ddir / "train.txt", ddir / "val.txt"
                ok = (train_p.is_file() and train_p.stat().st_size > 0
                      and val_p.is_file() and val_p.stat().st_size > 0)
                detail = (f"{sub} labels: train={_count_lines(train_p)} "
                          f"val={_count_lines(val_p)} @ {ver.dataset_dir}")
                if run.task == "rec":
                    dict_p = ddir / "character_dictionary.txt"
                    has_dict = dict_p.is_file()
                    ok = ok and has_dict
                    detail += f" dict={'ok' if has_dict else 'MISSING'}"
                add("dataset", ok, detail)
                blocking = _blocking_errors(Path(ver.dataset_dir))
                add("dataset_validation", not blocking,
                    f"validation_report blocking_errors={len(blocking)}"
                    + (f": {blocking[:3]}" if blocking else ""))
        else:
            add("synthetic_data", True,
                "smoke run generates synthetic TEST-ONLY data at start")

        lock_status = self.gpu_lock.status()
        lock_free = lock_status is None or lock_status.get("stale") or \
            lock_status.get("owner") == run.run_id
        add("gpu_lock", lock_free,
            "free" if lock_free else
            f"held by {lock_status.get('owner')} (pid {lock_status.get('pid')})")

        try:
            free = _disk_free(self.settings.workspace)
            add("disk", free >= DISK_MIN_FREE_BYTES,
                f"free={free / 1024**3:.1f} GiB (min {DISK_MIN_FREE_BYTES / 1024**3:.0f} GiB)")
        except OSError as e:
            add("disk", False, str(e))

        try:
            user_overrides = json.loads(run.overrides or "{}")
            batch = int(user_overrides.get("Train.loader.batch_size_per_card", 1))
            warn = ""
            if gpu and gpu.get("gpus") and gpu["gpus"][0]["mem_total_mib"] <= 8192 \
                    and batch > SAFE_BATCH_8GB:
                warn = (f"batch_size_per_card={batch} exceeds the validated safe "
                        f"batch (≤{SAFE_BATCH_8GB}) for 8 GB GPUs at 640×640 "
                        "(05B evidence); OOM risk")
            add("batch_safety", not warn, warn or f"batch_size_per_card={batch}",
                blocking=False)
        except (ValueError, TypeError):
            pass

        return {
            "ok": all(c["ok"] for c in checks if c["blocking"]),
            "checks": checks,
            "warnings": [c["detail"] for c in checks if not c["ok"] and not c["blocking"]],
            "collected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------- helpers

    def _build_overrides(
        self, run: TrainingRun, data_dir: str, train_labels: str, eval_labels: str
    ) -> dict:
        user = json.loads(run.overrides or "{}")
        merged = dict(user)
        cfg_info = json.loads(run.config_info or "{}")
        resume_override = cfg_info.get("resume_override") or {}
        merged.update(
            {
                "Train.dataset.data_dir": data_dir,
                "Train.dataset.label_file_list": [train_labels],
                "Eval.dataset.data_dir": data_dir,
                "Eval.dataset.label_file_list": [eval_labels],
                "Global.save_model_dir": str(Path(run.run_dir) / "output"),
                "Global.save_res_path": str(
                    Path(run.run_dir) / "output"
                    / ("rec_results_res.txt" if run.task == "rec"
                       else "det_results_res.txt")
                ),
                "Global.distributed": False,
            }
        )
        if run.task == "rec":
            # The run's own dictionary travels with the dataset version; the
            # derived base config keeps the official ppocrv5 default.
            merged["Global.character_dict_path"] = str(
                Path(data_dir) / "character_dictionary.txt"
            )
        # Official resume mechanism selected at creation time (Phase 06F item 3):
        # Global.checkpoints (full: weights + optimizer + epoch) when the
        # checkpoint has .pdopt/.states siblings, else Global.pretrained_model
        # (weights-only initialization), else the official base checkpoint.
        merged.update(resume_override or {"Global.pretrained_model": run.base_model_path})
        return merged

    def _resolve_dataset_version(self, session, run: TrainingRun) -> DatasetVersion | None:
        if not run.dataset_id or not run.dataset_version:
            return None
        return session.scalars(
            select(DatasetVersion).where(
                DatasetVersion.dataset_id == run.dataset_id,
                DatasetVersion.version_label == run.dataset_version,
            )
        ).first()

    def _require_run(self, run_id: str) -> TrainingRun:
        run = self.get_run(run_id)
        if run is None:
            raise OrchestratorError(f"run not found: {run_id}")
        return run

    def run_summary(self, run: TrainingRun) -> dict:
        return {
            "id": run.id,
            "run_id": run.run_id,
            "kind": run.kind,
            "task": run.task or "det",
            "status": run.status,
            "test_only": run.test_only,
            "dataset_id": run.dataset_id,
            "dataset_version": run.dataset_version,
            "base_model_name": run.base_model_name,
            "run_dir": run.run_dir,
            "epoch": run.epoch,
            "total_epochs": run.total_epochs,
            "global_step": run.global_step,
            "loss": run.loss,
            "lr": run.lr,
            "progress_message": run.progress_message,
            "error": run.error,
            "resumed_from": run.resumed_from,
            "duration_s": run.duration_s,
            "cancel_requested": run.cancel_requested,
            "created_at": run.created_at.isoformat() if run.created_at else "",
            "started_at": run.started_at.isoformat() if run.started_at else "",
            "finished_at": run.finished_at.isoformat() if run.finished_at else "",
        }

    @staticmethod
    def _error_tail(log_path: Path, n: int = 15) -> str:
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        keep = [l for l in lines[-80:] if l.strip()]
        return "\n".join(keep[-n:])

    @staticmethod
    def _write_json(path: Path, data) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except OSError:
            pass


class _PumpState:
    """Mutable state shared between the pump thread and finalization."""

    def __init__(self) -> None:
        self.last_progress: dict = {}
        self.metrics_latest: dict = {}
        self.history: list[dict] = []
        self.saved_paths: list[str] = []
        self.n_progress = 0
        self.gpu_peak_mib = 0
        self.last_error = ""


def _count_lines(path: Path) -> int:
    try:
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                return sum(1 for _ in f)
    except OSError:
        pass
    return 0


def _blocking_errors(version_dir: Path) -> list:
    try:
        report = json.loads(
            (version_dir / "validation_report.json").read_text(encoding="utf-8")
        )
        return list(report.get("blocking_errors") or [])
    except (OSError, ValueError):
        return ["validation_report.json missing or unreadable"]


def _disk_free(path: Path) -> int:
    import shutil

    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


def _validate_authorization(authorization: dict | None) -> dict:
    """Safety gate for real fine-tuning (spec: explicit user authorization)."""
    auth = dict(authorization or {})
    problems = []
    if auth.get("authorized") is not True:
        problems.append("authorized must be true (explicit user decision)")
    if not str(auth.get("note") or "").strip():
        problems.append("note is required (what the user authorized)")
    if auth.get("geometry_review_confirmed") is not True:
        problems.append(
            "geometry_review_confirmed must be true (dataset geometry review done)"
        )
    if problems:
        raise OrchestratorError(
            "real fine-tuning blocked by safety gate: " + "; ".join(problems)
        )
    auth["authorized_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return auth


def _authorization_complete(auth: dict) -> bool:
    return bool(
        auth.get("authorized") is True
        and str(auth.get("note") or "").strip()
        and auth.get("geometry_review_confirmed") is True
    )