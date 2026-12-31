"""Fake OCR worker for Studio backend tests (stdlib only).

Speaks the same JSON-lines protocol as ``backend/ocr_worker.py`` but never
loads models: deterministic detections/hypotheses, optional artificial delay
(``FAKE_WORKER_SLEEP_S``) for cancel tests.

Detections (image-coordinate quads):
  det-0000  [10,10]-[110,40]     -> paddle hypothesis "FAKE TEXT 1"
  det-0001  [200,10]-[300,40]    -> paddle hypothesis "FAKE TEXT 2"
  det-0002  identical to det-0000 -> duplicate-protection target
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time

DETECTIONS = [
    {"id": "det-0000",
     "polygon": [[10.0, 10.0], [110.0, 10.0], [110.0, 40.0], [10.0, 40.0]],
     "bbox": [10, 10, 110, 40], "confidence": 0.91, "scale": 1.0, "roi": None,
     "det_params": {"model": "PP-OCRv5_server_det", "thresh": 0.3}},
    {"id": "det-0001",
     "polygon": [[200.0, 10.0], [300.0, 10.0], [300.0, 40.0], [200.0, 40.0]],
     "bbox": [200, 10, 300, 40], "confidence": 0.88, "scale": 1.0, "roi": None,
     "det_params": {"model": "PP-OCRv5_server_det", "thresh": 0.3}},
    {"id": "det-0002",
     "polygon": [[10.0, 10.0], [110.0, 10.0], [110.0, 40.0], [10.0, 40.0]],
     "bbox": [10, 10, 110, 40], "confidence": 0.85, "scale": 1.0, "roi": None,
     "det_params": {"model": "PP-OCRv5_server_det", "thresh": 0.3}},
]


def _hyp(det_id: str, text: str, status: str = "ok") -> dict:
    return {
        "text_object_id": det_id,
        "engine": "paddleocr",
        "model_version": "PP-OCRv5_server_rec",
        "raw_text": text,
        "confidence": 0.9 if status == "ok" else None,
        "status": status,
        "error": None,
        "rotation": 0,
        "preprocess_variant": "original",
        "preprocess_params": {},
        "input_size": [30, 100],
        "model_input_size": [48, 320],
        "latency_ms": 12.0,
        "device": "fake-gpu",
        "char_dict": None,
        "evidence_path": None,
        "first_call": False,
        "notes": "fake worker hypothesis",
        "timestamp": time.time(),
    }


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    sleep_s = float(os.environ.get("FAKE_WORKER_SLEEP_S", "0"))
    emit({"type": "ready", "pid": os.getpid(), "python": sys.version.split()[0]})
    q: queue.Queue = queue.Queue()
    cancel_event = threading.Event()
    active: list = [None]

    def reader() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("cmd") == "cancel":
                jid = obj.get("job_id")
                cancelled_active = active[0] == jid
                if active[0] in (None, jid):
                    cancel_event.set()
                emit({"type": "cancel_ack", "job_id": jid,
                      "cancelled_active": cancelled_active})
                continue
            q.put(obj)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def nap() -> bool:
        """Sleep in small slices ONCE per job; returns True if cancelled."""
        if not nap.done:
            nap.done = True
            end = time.monotonic() + sleep_s
            while time.monotonic() < end:
                if cancel_event.is_set():
                    return True
                time.sleep(0.05)
            return cancel_event.is_set()
        return cancel_event.is_set()

    nap.done = False

    while True:
        cmd = q.get()
        if cmd is None:
            break
        ctype = cmd.get("cmd")
        job = cmd.get("job", {})
        job_id = job.get("job_id", "?")
        run_dir = job.get("run_dir", ".")
        active[0] = job_id
        cancel_event.clear()
        nap.done = False
        try:
            if ctype == "run":
                for stage in ("initializing", "detecting", "cropping",
                              "recognizing", "saving"):
                    emit({"type": "progress", "job_id": job_id,
                          "stage": stage})
                    if nap():
                        emit({"type": "result", "job_id": job_id,
                              "status": "cancelled", "error": "",
                              "summary": {}, "artifacts": {}})
                        break
                else:
                    mode = job.get("mode", "det_only")
                    hyps = []
                    if mode in ("det_paddle", "det_paddle_tesseract"):
                        hyps = [_hyp("det-0000", "FAKE TEXT 1"),
                                _hyp("det-0001", "FAKE TEXT 2")]
                    os.makedirs(run_dir, exist_ok=True)
                    with open(os.path.join(run_dir, "detections.json"),
                              "w", encoding="utf-8") as fh:
                        json.dump(DETECTIONS, fh)
                    with open(os.path.join(run_dir,
                                           "recognition_hypotheses.json"),
                              "w", encoding="utf-8") as fh:
                        json.dump(hyps, fh)
                    emit({"type": "result", "job_id": job_id,
                          "status": "completed", "error": "",
                      "summary": {"device": "fake-gpu",
                                  "det_model": job.get("det_model"),
                                  "det_model_ref": job.get("det_model_ref", ""),
                                  "det_test_only": bool(
                                      job.get("det_test_only", False)),
                                  "resolution": {"mode": "fixed",
                                                 "limit_side_len": 1920},
                                      "counts": {"detections": len(DETECTIONS),
                                                 "hypotheses": len(hyps)}},
                          "artifacts": {}})
            elif ctype == "recognize_one":
                emit({"type": "progress", "job_id": job_id,
                      "stage": "recognizing"})
                if nap():
                    emit({"type": "result", "job_id": job_id,
                          "status": "cancelled", "error": "", "summary": {},
                          "artifacts": {}})
                else:
                    os.makedirs(run_dir, exist_ok=True)
                    hyp_path = os.path.join(run_dir,
                                            "recognition_hypotheses.json")
                    with open(hyp_path, "w", encoding="utf-8") as fh:
                        json.dump([_hyp(job.get("annotation_code", "single"),
                                        "RERUN TEXT")], fh)
                    emit({"type": "result", "job_id": job_id,
                          "status": "completed", "error": "",
                          "summary": {"counts": {"hypotheses": 1}},
                          "artifacts": {"hypotheses": hyp_path}})
            elif ctype == "shutdown":
                emit({"type": "bye"})
                break
            else:
                emit({"type": "error", "error": f"unknown cmd {ctype}"})
        finally:
            active[0] = None


if __name__ == "__main__":
    main()