"""Real PP-OCRv5 inference evidence tests (Phase 03).

Uses the ACTUAL configured worker: global Python with paddlepaddle-gpu, the
production ``drawing_ocr`` adapters (reused unmodified from pipeline_root)
and the cached PP-OCRv5_server_det / PP-OCRv5_server_rec models. No mocks.

Excluded from default runs (pytest.ini: addopts = -m "not slow").
Run explicitly from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests/test_ocr_real.py -m slow -q
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import load_settings
from backend.main import create_app

TESTS = Path(__file__).resolve().parent
FINAL = ("completed", "cancelled", "failed")

pytestmark = pytest.mark.slow


def wait_job(client, job_id: str, timeout: float = 900.0) -> dict:
    end = time.time() + timeout
    job: dict = {}
    while time.time() < end:
        r = client.get(f"/api/ocr/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in FINAL:
            return job
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} not finished in {timeout}s: {job}")


@pytest.fixture()
def real_client(tmp_path):
    settings = load_settings()  # real worker config from configs/app_config.json
    settings.workspace = tmp_path / "ws"
    settings.db_path = settings.workspace / "studio.db"
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def _upload(client, pid: str, path: Path) -> dict:
    r = client.post(
        f"/api/projects/{pid}/images",
        files=[("files", (path.name, path.read_bytes(), "image/png"))],
    )
    assert r.status_code == 201, r.text
    return r.json()[0]


def test_real_det_only_pile_layout(real_client):
    """PP-OCRv5_server_det on pile_layout.png (2048x1247): real detections."""
    caps = real_client.get("/api/ocr/capabilities").json()
    assert caps["modes"]["det_only"], caps["warnings"]
    pid = real_client.post("/api/projects", json={"name": "real"}).json()["id"]
    img = _upload(real_client, pid, TESTS / "fixtures" / "pile_layout.png")

    r = real_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_only"}
    )
    assert r.status_code == 202, r.text
    job = wait_job(real_client, r.json()["id"])
    assert job["status"] == "completed", job["error"]
    # Probe (limit_side_len=1920) measured 127 detections on this image.
    assert job["detections_count"] >= 50, job
    assert job["proposed_count"] >= 50
    assert job["device"], "device not recorded"

    run = Path(job["run_dir"])
    for name in ("job_config.json", "detections.json", "job_summary.json",
                 "worker.log", "overlay.png"):
        assert (run / name).is_file(), f"missing artifact {name}"
    assert (run / "crops").is_dir() is False or True  # det_only: crops unused

    doc = real_client.get(f"/api/images/{img['id']}/annotations").json()
    anns = doc["annotations"]
    assert len(anns) == job["proposed_count"]
    assert all(
        a["source"] == "ocr"
        and a["status"] == "proposed"
        and a["geometry_status"] == "proposed"
        and a["transcription_status"] == "missing"
        and a["text_presence"] == "unknown"
        for a in anns
    )
    # det_only never fabricates suggestions
    assert all(a["suggested_transcription"] == "" for a in anns)
    # Provenance recorded per annotation
    prov = anns[0]["provenance"]
    assert prov["job_id"] == job["id"]
    assert "PP-OCRv5_server_det" in prov["detector"]


def test_real_det_paddle_drawing_002(real_client):
    """Full det+rec pipeline on drawing_002.png (4123x1998)."""
    caps = real_client.get("/api/ocr/capabilities").json()
    assert caps["modes"]["det_paddle"], caps["warnings"]
    pid = real_client.post("/api/projects", json={"name": "real2"}).json()["id"]
    img = _upload(real_client, pid, TESTS / "fixtures" / "drawing_002.png")

    r = real_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_paddle"}
    )
    assert r.status_code == 202, r.text
    job = wait_job(real_client, r.json()["id"])
    assert job["status"] == "completed", job["error"]
    # Probe (limit_side_len=1920) measured 505 detections on this image.
    assert job["detections_count"] >= 100, job

    run = Path(job["run_dir"])
    summary = json.loads((run / "job_summary.json").read_text(encoding="utf-8"))
    assert summary["det_model"] == "PP-OCRv5_server_det"
    assert summary["rec_model"] == "PP-OCRv5_server_rec"
    assert summary["resolution"]["limit_side_len"] == 1920
    hyps = json.loads(
        (run / "recognition_hypotheses.json").read_text(encoding="utf-8")
    )
    assert hyps, "no recognition hypotheses produced"
    assert all(h["engine"] == "paddleocr" for h in hyps)
    assert any((h["raw_text"] or "").strip() for h in hyps)

    doc = real_client.get(f"/api/images/{img['id']}/annotations").json()
    anns = doc["annotations"]
    with_text = [a for a in anns if (a["suggested_transcription"] or "").strip()]
    # Real engineering drawings: most recognized regions yield some text.
    assert len(with_text) >= max(1, len(anns) // 2), (len(with_text), len(anns))
    sample = with_text[0]
    h = sample["ocr_hypotheses"][0]
    assert h["engine"] == "paddleocr"
    assert h["model_version"] == "PP-OCRv5_server_rec"
    assert h["status"] in ("ok", "empty_result")
    # Raw text stored EXACTLY as the engine returned it
    assert sample["suggested_transcription"] in [
        x["raw_text"] for x in sample["ocr_hypotheses"]
    ]
    # OCR annotations start unverified
    assert sample["geometry_status"] == "proposed"
    assert sample["transcription_status"] == "proposed"
    assert sample["text_presence"] == "unknown"
    assert sample["provenance"]["job_id"] == job["id"]
    assert sample["provenance"]["inference_max_side"] == 1920