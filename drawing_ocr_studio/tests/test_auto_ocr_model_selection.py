"""Phase 06G backend tests: per-job detection-model selection for Auto-OCR.

Covers registry-ref resolution (``resolve_det_model``), worker model-dir
precedence, the auto-annotate route (400 on unknown/unusable refs; payload
wiring end-to-end with the fake worker) and annotation provenance.

Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests/test_auto_ocr_model_selection.py -q
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app
from backend.services.ocr_jobs import resolve_det_model

TESTS = Path(__file__).resolve().parent
FAKE_WORKER = str(TESTS / "fake_ocr_worker.py")
ARCH = "PP-OCRv5_server_det"
REC = "PP-OCRv5_server_rec"
FINAL = ("completed", "cancelled", "failed")


# ------------------------------------------------------------------ helpers

class _StubQuery:
    def __init__(self, row):
        self._row = row

    def filter(self, *a, **k):
        return self

    def one_or_none(self):
        return self._row


class _StubSession:
    """Mimics the TrainingRun lookup inside discover_models."""

    def __init__(self, row=None):
        self._row = row

    def query(self, *m):
        return _StubQuery(self._row)


def _make_export(tmp_path: Path, run_id: str = "ft_run_001"):
    """Settings + a fake Phase 05D export dir under training_runs/."""
    settings = Settings(workspace=tmp_path / "ws")
    run_dir = settings.training_runs_dir / run_id
    inf = run_dir / "export" / "inference_model"
    inf.mkdir(parents=True)
    (inf / "inference.json").write_text("{}", encoding="utf-8")
    (inf / "inference.pdiparams").write_bytes(b"\x00\x01")
    (inf / "inference.yml").write_text(
        f"Global:\n  model_name: {ARCH}\n", encoding="utf-8"
    )
    return settings, run_dir, inf


def make_png(width: int = 64, height: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def create_project(client) -> str:
    r = client.post("/api/projects", json={"name": "P", "description": ""})
    assert r.status_code == 201
    return r.json()["id"]


def upload_image(client, pid: str) -> dict:
    r = client.post(
        f"/api/projects/{pid}/images",
        files=[("files", ("draw.png", make_png(), "image/png"))],
    )
    assert r.status_code == 201, r.text
    return r.json()[0]


def wait_job(client, job_id: str, timeout: float = 30.0) -> dict:
    end = time.time() + timeout
    job: dict = {}
    while time.time() < end:
        r = client.get(f"/api/ocr/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in FINAL:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} not finished in {timeout}s: {job}")


@pytest.fixture()
def ocr_env(tmp_path, monkeypatch):
    """App on the FAKE worker + one fake ft export in the test workspace."""
    monkeypatch.setenv("FAKE_WORKER_SLEEP_S", "0")
    settings = Settings(workspace=tmp_path / "workspace")
    settings.ocr.worker_python = sys.executable
    settings.ocr.worker_script = FAKE_WORKER
    pipeline = tmp_path / "pipeline"
    (pipeline / "drawing_ocr").mkdir(parents=True)
    (pipeline / "drawing_ocr" / "__init__.py").write_text("")
    settings.ocr.pipeline_root = str(pipeline)
    model_root = tmp_path / "models"
    (model_root / ARCH).mkdir(parents=True)
    (model_root / REC).mkdir(parents=True)
    settings.ocr.model_root = str(model_root)
    tess = tmp_path / "tesseract.exe"
    tess.write_bytes(b"")
    settings.ocr.tesseract_exe = str(tess)
    run_dir = settings.training_runs_dir / "ft_run_001"
    inf = run_dir / "export" / "inference_model"
    inf.mkdir(parents=True)
    (inf / "inference.json").write_text("{}", encoding="utf-8")
    (inf / "inference.pdiparams").write_bytes(b"\x00\x01")
    (inf / "inference.yml").write_text(
        f"Global:\n  model_name: {ARCH}\n", encoding="utf-8"
    )
    app = create_app(settings)
    with TestClient(app) as c:
        yield c, settings, str(inf)


# ------------------------------------------------------- resolve_det_model

def test_resolve_empty_ref_is_none(tmp_path):
    settings, _, _ = _make_export(tmp_path)
    assert resolve_det_model(_StubSession(), settings, "") is None
    assert resolve_det_model(_StubSession(), settings, None) is None


def test_resolve_unknown_ref_raises(tmp_path):
    settings, _, _ = _make_export(tmp_path)
    with pytest.raises(ValueError, match="unknown detection model"):
        resolve_det_model(_StubSession(), settings, "ft:nope")


def test_resolve_exported_ref(tmp_path):
    settings, run_dir, inf = _make_export(tmp_path)
    row = SimpleNamespace(test_only=True, kind="smoke",
                          dataset_id=None, dataset_version=None)
    got = resolve_det_model(_StubSession(row), settings, f"ft:{run_dir.name}")
    assert got["model_id"] == f"ft:{run_dir.name}"
    assert got["model_dir"] == str(inf)
    # The name stays the official architecture (paddlex binding constraint).
    assert got["model_name"] == ARCH
    assert got["test_only"] is True


def test_resolve_checkpoint_only_raises(tmp_path, monkeypatch):
    settings, _, _ = _make_export(tmp_path)
    entry = {
        "model_id": f"pretrained:{ARCH}", "model_type": "det",
        "needs_prepare_export": True, "inference_artifact_paths": {},
        "test_only": False, "architecture": ARCH,
    }
    monkeypatch.setattr(
        "backend.evaluation.models_registry.discover_models",
        lambda session, settings: [entry],
    )
    with pytest.raises(ValueError, match="checkpoint-only"):
        resolve_det_model(_StubSession(), settings, f"pretrained:{ARCH}")


def test_resolve_non_det_model_raises(tmp_path, monkeypatch):
    settings, _, _ = _make_export(tmp_path)
    entry = {
        "model_id": "ft:rec_run", "model_type": "rec",
        "needs_prepare_export": False, "inference_artifact_paths": {},
        "test_only": False, "architecture": "PP-OCRv5_server_rec",
    }
    monkeypatch.setattr(
        "backend.evaluation.models_registry.discover_models",
        lambda session, settings: [entry],
    )
    with pytest.raises(ValueError, match="not a detection model"):
        resolve_det_model(_StubSession(), settings, "ft:rec_run")


def test_resolve_missing_export_dir_raises(tmp_path, monkeypatch):
    settings, _, _ = _make_export(tmp_path)
    entry = {
        "model_id": "ft:gone", "model_type": "det",
        "needs_prepare_export": False,
        "inference_artifact_paths": {
            "inference_yml": str(tmp_path / "nowhere" / "inference.yml")
        },
        "test_only": False, "architecture": ARCH,
    }
    monkeypatch.setattr(
        "backend.evaluation.models_registry.discover_models",
        lambda session, settings: [entry],
    )
    with pytest.raises(ValueError, match="export directory is missing"):
        resolve_det_model(_StubSession(), settings, "ft:gone")


# --------------------------------------------------------- worker model dir

def test_worker_model_dir_precedence(tmp_path):
    from backend import ocr_worker

    explicit = tmp_path / "ft_export"
    explicit.mkdir()
    cache = tmp_path / "cache"
    (cache / ARCH).mkdir(parents=True)
    (cache / REC).mkdir(parents=True)
    job = {
        "det_model": ARCH, "rec_model": REC, "model_root": str(cache),
        "det_model_dir": str(explicit),
    }
    # explicit det dir wins over model_root/name
    assert ocr_worker._model_dir(job, "det") == str(explicit)
    # rec role ignores det_model_dir
    assert ocr_worker._model_dir(job, "rec") == str(cache / REC)
    # no explicit dir -> model_root/name
    bare = {**job, "det_model_dir": ""}
    assert ocr_worker._model_dir(bare, "det") == str(cache / ARCH)
    # missing explicit dir fails loudly, never silently falls back
    with pytest.raises(FileNotFoundError):
        ocr_worker._model_dir(
            {**job, "det_model_dir": str(tmp_path / "gone")}, "det"
        )


# ------------------------------------------------------- route + end-to-end

def test_route_unknown_det_model_400(ocr_env):
    client, _, _ = ocr_env
    pid = create_project(client)
    img = upload_image(client, pid)
    r = client.post(
        f"/api/images/{img['id']}/auto-annotate",
        json={"mode": "det_only", "det_model": "ft:nope"},
    )
    assert r.status_code == 400
    assert "unknown detection model" in r.json()["detail"]
    # Failed resolution must not leave a queued job row behind.
    assert client.get(f"/api/images/{img['id']}/ocr-jobs").json() == []


def test_route_ft_ref_runs_with_export_dir(ocr_env):
    client, _, inf = ocr_env
    pid = create_project(client)
    img = upload_image(client, pid)
    r = client.post(
        f"/api/images/{img['id']}/auto-annotate",
        json={"mode": "det_only", "det_model": "ft:ft_run_001"},
    )
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["id"])
    assert job["status"] == "completed", job["error"]

    cfg = json.loads((Path(job["run_dir"]) / "job_config.json")
                     .read_text(encoding="utf-8"))
    assert cfg["det_model"] == ARCH          # official architecture name
    assert cfg["det_model_dir"] == inf       # weights swapped per job
    assert cfg["det_model_ref"] == "ft:ft_run_001"
    assert cfg["det_test_only"] is True      # no TrainingRun row -> TEST-ONLY

    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    anns = doc["annotations"]
    assert anns
    for a in anns:
        assert a["provenance"]["det_model_ref"] == "ft:ft_run_001"
        assert a["provenance"]["det_test_only"] is True
        assert a["provenance"]["detector"] == f"{ARCH}@fake-gpu"


def test_route_default_uses_config_model(ocr_env):
    client, settings, inf = ocr_env
    pid = create_project(client)
    img = upload_image(client, pid)
    r = client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_only"}
    )
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["id"])
    assert job["status"] == "completed", job["error"]

    cfg = json.loads((Path(job["run_dir"]) / "job_config.json")
                     .read_text(encoding="utf-8"))
    assert cfg["det_model"] == settings.ocr.det_model
    assert cfg["det_model_dir"] == ""
    assert cfg["det_model_ref"] == ""
    assert cfg["det_test_only"] is False

    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    for a in doc["annotations"]:
        assert a["provenance"]["det_model_ref"] == ""
        assert a["provenance"]["det_test_only"] is False