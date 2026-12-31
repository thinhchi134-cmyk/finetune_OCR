"""Dataset export job management (Phase 04 spec §15).

Large exports run outside the HTTP request process on a dedicated worker
thread (in-process queue, same pattern as the OCR job manager). Exports write
to a staging directory and only publish after integrity verification; failed
or cancelled runs never appear as valid training datasets.
"""
from __future__ import annotations

import json
import threading
import queue
import traceback
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select

from ..config import Settings
from ..database.models import Dataset, DatasetJob
from . import exporter

FINAL_JOB_STATES = {"completed", "cancelled", "failed"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DatasetJobManager:
    def __init__(self, settings: Settings, session_factory):
        self.settings = settings
        self._session_factory = session_factory
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._cancel_events: dict[str, threading.Event] = {}
        self._loop_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self._fail_stale_jobs()
        with self._lock:
            if self._loop_thread is None or not self._loop_thread.is_alive():
                self._stop.clear()
                self._loop_thread = threading.Thread(
                    target=self._loop, name="dataset-job-manager", daemon=True
                )
                self._loop_thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._queue.put(None)

    def _fail_stale_jobs(self) -> None:
        """Jobs left pending by a previous server process can never finish."""
        session = self._session_factory()
        try:
            stale = session.scalars(
                select(DatasetJob).where(DatasetJob.status.notin_(FINAL_JOB_STATES))
            ).all()
            for job in stale:
                job.status = "failed"
                job.error = "server restarted while the job was pending"
                job.finished_at = _utcnow()
            if stale:
                session.commit()
        finally:
            session.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get()
            if job_id is None:
                break
            self._run(job_id)

    # ---------------------------------------------------------------- submit

    def submit(self, dataset: Dataset, version_label: str, cfg: dict,
               snapshot: dict) -> DatasetJob:
        session = self._session_factory()
        try:
            job = DatasetJob(
                dataset_id=dataset.id,
                version_label=version_label,
                status="queued",
                config=json.dumps(cfg, ensure_ascii=False),
                snapshot=json.dumps(snapshot, ensure_ascii=False),
                staging_dir=str(
                    self.settings.workspace / "datasets" / ".staging" / "job"
                ),
                label_format_version=exporter.LABEL_FORMAT_VERSION,
                model_family=exporter.MODEL_FAMILY,
            )
            session.add(job)
            session.commit()
            job.staging_dir = str(
                self.settings.workspace / "datasets" / ".staging" / job.id
            )
            session.commit()
            job_id = job.id
        finally:
            session.close()
        self._queue.put(job_id)
        session = self._session_factory()
        try:
            return session.get(DatasetJob, job_id)
        finally:
            session.close()

    # ---------------------------------------------------------------- cancel

    def cancel(self, job_id: str) -> bool:
        session = self._session_factory()
        try:
            job = session.get(DatasetJob, job_id)
            if job is None or job.status in FINAL_JOB_STATES:
                return False
            job.cancel_requested = True
            session.commit()
        finally:
            session.close()
        with self._lock:
            event = self._cancel_events.get(job_id)
        if event is not None:
            event.set()
        return True

    # ------------------------------------------------------------------- run

    def _run(self, job_id: str) -> None:
        session = self._session_factory()
        event = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = event
        try:
            job = session.get(DatasetJob, job_id)
            if job is None or job.cancel_requested:
                return
            dataset = session.get(Dataset, job.dataset_id)
            cfg = json.loads(job.config or "{}")
            job.started_at = _utcnow()
            session.commit()
            cancel = lambda: event.is_set() or job.cancel_requested  # noqa: E731
            try:
                exporter.run_export(
                    self.settings, job, session, dataset, job.version_label, cfg,
                    cancel,
                )
                job.status = "completed"
                job.progress_message = "published"
                job.finished_at = _utcnow()
                session.commit()
            except exporter.CancelledExport:
                session.rollback()
                job = session.get(DatasetJob, job_id)
                job.status = "cancelled"
                job.finished_at = _utcnow()
                session.commit()
            except Exception as exc:  # noqa: BLE001
                session.rollback()
                job = session.get(DatasetJob, job_id)
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.progress_message = traceback.format_exc(limit=6)
                job.finished_at = _utcnow()
                session.commit()
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)
            session.close()