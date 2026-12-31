"""Phase 05C — single-trainer GPU lock.

A file lock (``workspace/training_runs/.gpu_lock``) guarantees only ONE
training subprocess may hold the GPU at a time, even across backend restarts
or concurrent Studio instances. The lock file stores owner (run id), pid and
timestamp; a lock whose owning process is dead is treated as stale and may be
taken over (logged as an event by the caller).

PID liveness: POSIX uses ``os.kill(pid, 0)``; Windows uses
``OpenProcess``/``GetExitCodeProcess`` via ctypes (never ``os.kill`` on
Windows — it maps to TerminateProcess for non-signal values).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        else:
            os.kill(pid, 0)
            return True
    except (OSError, ValueError):
        return False


class GpuLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- state

    def status(self) -> dict | None:
        """Current lock contents, or None when free. Adds ``stale`` flag."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        pid = int(data.get("pid") or 0)
        data["stale"] = not _pid_alive(pid)
        return data

    # ------------------------------------------------------------- control

    def acquire(self, owner: str, pid: int | None = None) -> tuple[bool, dict | None]:
        """Atomically take the lock. Returns (acquired, existing_status).

        A stale lock (owner process dead) is broken and re-acquired; the
        returned ``existing_status`` describes the lock that was broken.
        """
        payload = json.dumps(
            {
                "owner": owner,
                "pid": pid if pid is not None else os.getpid(),
                "acquired_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
        broken = None
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                existing = self.status()
                if existing and existing.get("stale"):
                    broken = broken or existing
                    try:
                        self.path.unlink()
                        continue
                    except OSError:
                        return False, existing
                return False, existing
            else:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                return True, broken

    def release(self, owner: str | None = None) -> bool:
        """Release the lock (only when owned by ``owner``, unless None)."""
        try:
            current = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if owner is not None and current.get("owner") != owner:
            return False
        try:
            self.path.unlink()
            return True
        except OSError:
            return False