"""Phase 05C/05D tests: orchestrator lifecycle, safety gates, GPU lock,
log parsing, checkpoint discovery, stop/resume/recovery and the training
API — all with a fake training worker (no paddle, no GPU).

The fake worker (``fake_training_worker.py``) replays the exact log format
verified in the 05B smoke run and creates official-named checkpoint files.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database.models import TrainingRun
from backend.database.session import Database
from backend.main import create_app
from backend.training import base_models
from backend.training.export import ExportError, _parse_pred_txt, resolve_checkpoint
from backend.training.gpulock import GpuLock, _pid_alive
from backend.training.logparser import parse_line
from backend.training.orchestrator import (
    FINAL_STATES,
    OrchestratorError,
    TrainingOrchestrator,
)
from test_training import BASE_YML

FAKE_WORKER = Path(__file__).resolve().parent / "fake_training_worker.py"

TEST_REF = {
    "name": "TEST_BASE_DET",
    "kind": "official_training_checkpoint",
    "filename": "test_base.pdparams",
    "url": "https://example.com/test_base.pdparams",
    "source_doc": "test",
    "expected_size_bytes": None,
    "expected_sha256": None,
}

FAKE_ENV = {
    "training_python": {
        "python": "3.12.10",
        "executable": sys.executable,
        "packages": {"paddlepaddle-gpu": "3.2.2", "lmdb": "3.0.0"},
    },
    "gpu": {
        "gpus": [
            {
                "name": "FakeGPU 8GB",
                "driver_version": "1.0",
                "mem_total_mib": 8192,
                "mem_used_mib": 100,
                "mem_free_mib": 8000,
                "compute_cap": "8.6",
            }
        ]
    },
    "repo": {"exists": True, "commit": "fake0000", "tag": "v3.8.0",
             "base_config_exists": True},
    "disk": {"path": "ws", "total_bytes": 1024**3, "free_bytes": 100 * 1024**3},
    "warnings": [],
}


def _make_fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "PaddleOCR"
    (repo / "tools").mkdir(parents=True)
    shutil.copy2(FAKE_WORKER, repo / "tools" / "train.py")
    cfg_dir = repo / "configs" / "det" / "PP-OCRv5"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "PP-OCRv5_server_det.yml").write_text(BASE_YML, encoding="utf-8")
    return repo


def _make_settings(tmp_path: Path, repo: Path) -> Settings:
    settings = Settings(workspace=tmp_path / "ws")
    settings.training.training_repo = str(repo)
    settings.training.training_python = sys.executable
    return settings


def _write_test_base_model(settings: Settings) -> None:
    d = settings.base_models_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / TEST_REF["filename"]).write_bytes(b"test-base-weights")


def _wait_terminal(orch: TrainingOrchestrator, run_id: str, timeout: float = 90.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = orch.get_run(run_id)
        if run is not None and run.status in FINAL_STATES:
            return run
        time.sleep(0.2)
    run = orch.get_run(run_id)
    raise AssertionError(
        f"run {run_id} not terminal in {timeout}s (status={run.status if run else '?'})"
    )


@pytest.fixture()
def orch_env(tmp_path, monkeypatch):
    repo = _make_fake_repo(tmp_path)
    settings = _make_settings(tmp_path, repo)
    _write_test_base_model(settings)
    monkeypatch.setattr(base_models, "BASE_MODELS", [TEST_REF])
    database = Database(settings.db_path)
    database.init_db()
    orch = TrainingOrchestrator(settings, database.session_factory)
    monkeypatch.setattr(
        orch, "environment_report",
        lambda force=False, max_age_s=0.0: json.loads(json.dumps(FAKE_ENV)),
    )
    orch.start()
    yield SimpleNamespace(
        orch=orch, settings=settings, session_factory=database.session_factory,
        tmp=tmp_path, repo=repo,
    )
    orch.shutdown()


# ---------------------------------------------------------------- logparser


def test_logparser_real_smoke_lines():
    p = parse_line(
        "[2026-12-30 10:44:07] ppocr INFO: epoch: [1/1], global_step: 1, "
        "lr: 0.000000, loss: 2.995474, loss_shrink_maps: 1.483433, "
        "loss_threshold_maps: 0.909946, loss_binary_maps: 0.301048, "
        "loss_cbn: 0.301048, avg_reader_cost: 0.19837 s, "
        "avg_batch_cost: 1.20352 s, avg_samples: 2.0, "
        "ips: 1.66179 samples/s, eta: 0:00:02, "
        "max_mem_reserved: 3594 MB, max_mem_allocated: 2755 MB"
    )
    assert p["type"] == "progress"
    assert (p["epoch"], p["total_epochs"], p["global_step"]) == (1, 1, 1)
    assert p["loss"] == pytest.approx(2.995474)
    assert p["ips"] == pytest.approx(1.66179)
    assert p["eta"] == "0:00:02"
    assert p["max_mem_reserved_mib"] == 3594
    assert p["max_mem_allocated_mib"] == 2755

    b = parse_line(
        "[2026-12-30 10:44:08] ppocr INFO: best metric, hmean: 0, "
        "is_float16: False, precision: 0, recall: 0.0, "
        "fps: 11.015119085448964, best_epoch: 1"
    )
    assert b["type"] == "best"
    assert b["hmean"] == 0.0
    assert b["best_epoch"] == 1

    e = parse_line(
        "[2026-12-30 10:44:07] ppocr INFO: cur metric, precision: 0, "
        "recall: 0.0, hmean: 0, fps: 11.015119085448964"
    )
    assert e["type"] == "eval"

    s = parse_line(
        "[2026-12-30 10:44:09] ppocr INFO: save model in "
        "C:\\ws\\training_runs\\r1\\output\\latest"
    )
    assert s["type"] == "save_model"
    assert s["path"].endswith("latest")

    assert parse_line("RuntimeError: boom")["type"] == "error"
    assert parse_line("some unrelated line") is None
    assert parse_line("") is None


# ----------------------------------------------------------------- gpulock


def test_gpulock_acquire_release(tmp_path):
    lock = GpuLock(tmp_path / "locks" / ".gpu_lock")
    ok, existing = lock.acquire("run_a", pid=os.getpid())
    assert ok and existing is None
    ok2, existing2 = lock.acquire("run_b", pid=os.getpid())
    assert not ok2 and existing2["owner"] == "run_a" and not existing2["stale"]
    assert lock.release("run_b") is False  # not the owner
    assert lock.release("run_a") is True
    assert lock.status() is None


def test_gpulock_stale_steal(tmp_path):
    if _pid_alive(999999):  # pragma: no cover — extremely unlikely
        pytest.skip("pid 999999 happens to be alive on this machine")
    lock = GpuLock(tmp_path / ".gpu_lock")
    lock.path.write_text(
        json.dumps({"owner": "ghost", "pid": 999999, "acquired_utc": "x"}),
        encoding="utf-8",
    )
    assert lock.status()["stale"] is True
    ok, broken = lock.acquire("run_new", pid=os.getpid())
    assert ok and broken["owner"] == "ghost"
    assert lock.status()["owner"] == "run_new"


# ------------------------------------------------------------ create gates


def test_create_run_rejects_unknown_override(orch_env):
    with pytest.raises(OrchestratorError, match="not allowed"):
        orch_env.orch.create_run(kind="smoke", overrides={"Loss.name": "X"})
    with pytest.raises(OrchestratorError, match="kind"):
        orch_env.orch.create_run(kind="quantum")


def test_real_run_safety_gates(orch_env):
    o = orch_env.orch
    with pytest.raises(OrchestratorError, match="require dataset_id"):
        o.create_run(kind="real")
    with pytest.raises(OrchestratorError, match="safety gate"):
        o.create_run(kind="real", dataset_id="d1", dataset_version="v1")
    with pytest.raises(OrchestratorError, match="geometry_review_confirmed"):
        o.create_run(
            kind="real", dataset_id="d1", dataset_version="v1",
            authorization={"authorized": True, "note": "yes"},
        )
    with pytest.raises(OrchestratorError, match="safety gate"):
        o.create_run(
            kind="real", dataset_id="d1", dataset_version="v1",
            authorization={"authorized": True, "note": "ok",
                           "geometry_review_confirmed": False},
        )


def test_create_smoke_marks_test_only(orch_env):
    run = orch_env.orch.create_run(kind="smoke")
    assert run.kind == "smoke"
    assert run.test_only is True
    assert run.status == "created"
    assert Path(run.run_dir).is_dir()
    assert (Path(run.run_dir) / "output").is_dir()
    overrides = json.loads(run.overrides)
    assert overrides["Global.distributed"] is False  # system-forced
    assert overrides["Global.epoch_num"] == 1  # smoke default


# -------------------------------------------------------------- lifecycle


def test_smoke_lifecycle_success(orch_env):
    o = orch_env.orch
    run = o.create_run(kind="smoke", overrides={"Global.epoch_num": 2})
    o.start_run(run.run_id)
    run = _wait_terminal(o, run.run_id)
    assert run.status == "completed", run.error
    assert run.error == ""

    detail = o.run_detail(run.run_id)
    ck = {Path(c["path"]).name for c in detail["checkpoints"]}
    assert {"latest.pdparams", "best_accuracy.pdparams"} <= ck
    assert any(c["filename"] == "iter_epoch_1.pdparams" for c in detail["checkpoints"])
    assert detail["best_checkpoint"]["value"] == pytest.approx(0.42)
    assert detail["best_checkpoint"]["path"].endswith("best_accuracy.pdparams")
    assert len(detail["metrics_history"]) == 2  # 2 epochs → 2 best lines
    assert detail["metrics_latest"]["hmean"] == pytest.approx(0.42)
    assert detail["gpu_stats"]["max_mem_reserved_mib"] == 3594

    run_dir = Path(run.run_dir)
    assert (run_dir / "train.log").is_file()
    log_text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "best metric" in log_text and "save model in" in log_text
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_only"] is True
    assert manifest["exit_code"] == 0
    assert manifest["preflight"]["ok"] is True
    # synthetic dataset was generated in the official split layout
    assert (run_dir / "data" / "det" / "train.txt").is_file()
    assert (run_dir / "data" / "det" / "val.txt").is_file()
    assert list((run_dir / "data" / "det" / "images").glob("syn_*.png"))
    # GPU lock released after completion
    assert o.gpu_lock.status() is None
    # events recorded
    levels = {e["level"] for e in detail["events"]}
    assert "info" in levels


def test_smoke_failure_mode(orch_env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "fail")
    o = orch_env.orch
    run = o.create_run(kind="smoke")
    o.start_run(run.run_id)
    run = _wait_terminal(o, run.run_id)
    assert run.status == "failed"
    assert "exit code 1" in run.error
    log_text = (Path(run.run_dir) / "train.log").read_text(encoding="utf-8")
    assert "Traceback" in log_text
    assert o.gpu_lock.status() is None  # lock still released on failure


def test_stop_run(orch_env, monkeypatch):
    monkeypatch.setenv("FAKE_TRAIN_MODE", "slow")
    o = orch_env.orch
    run = o.create_run(kind="smoke")
    o.start_run(run.run_id)
    deadline = time.time() + 30
    while time.time() < deadline:
        r = o.get_run(run.run_id)
        if r.status == "running" and json.loads(r.process_info or "{}").get("pid"):
            break
        time.sleep(0.2)
    else:
        pytest.fail("run never reached 'running' state")
    res = o.stop_run(run.run_id)
    assert res["signalled"] is True
    run = _wait_terminal(o, run.run_id, timeout=30)
    assert run.status == "cancelled"
    assert o.gpu_lock.status() is None


def test_stop_finished_run_rejected(orch_env):
    o = orch_env.orch
    run = o.create_run(kind="smoke")
    o.start_run(run.run_id)
    _wait_terminal(o, run.run_id)
    with pytest.raises(OrchestratorError):
        o.stop_run(run.run_id)


def test_resume_run_continues_from_checkpoint(orch_env):
    o = orch_env.orch
    run = o.create_run(kind="smoke")
    o.start_run(run.run_id)
    run = _wait_terminal(o, run.run_id)
    assert run.status == "completed"
    best_path = json.loads(run.best_checkpoint)["path"]
    assert best_path.endswith("best_accuracy.pdparams")

    new_run = o.resume_run(run.run_id)
    assert new_run.resumed_from == run.run_id
    # The fake worker's checkpoints have no .pdopt/.states siblings, so the
    # official full-resume branch is unavailable: the run must fall back to
    # "continue from weights" (Global.pretrained_model), Phase 06F item 3.
    assert json.loads(new_run.config_info or "{}").get("resume_kind") == \
        "weights_only"
    new_run = _wait_terminal(o, new_run.run_id)
    assert new_run.status == "completed", new_run.error
    info = json.loads(
        (Path(new_run.run_dir) / "worker_info.json").read_text(encoding="utf-8")
    )
    assert info["pretrained_model"] == best_path
    assert info.get("checkpoints") in (None, "")
    cfg = yaml.safe_load(
        (Path(new_run.run_dir) / "config_run.yml").read_text(encoding="utf-8"))
    assert cfg["Global"].get("checkpoints") in (None, "")
    assert new_run.test_only is True  # smoke stays smoke


def test_resume_override_for_selects_official_mechanism(tmp_path):
    """Phase 06F item 3: Global.checkpoints (full resume) only when the
    official .pdopt/.states siblings exist, else weights-only initialization."""
    from backend.training.orchestrator import resume_override_for

    out = tmp_path / "output"
    out.mkdir()
    ck = out / "best_accuracy.pdparams"
    ck.write_bytes(b"x")

    sel = resume_override_for(str(ck))
    assert sel["kind"] == "weights_only"
    assert sel["override"] == {"Global.pretrained_model": str(ck)}

    (out / "best_accuracy.pdopt").write_bytes(b"x")
    sel = resume_override_for(str(ck))
    assert sel["kind"] == "full"
    assert sel["override"] == {"Global.checkpoints": str(out / "best_accuracy")}

    (out / "best_accuracy.pdparams").unlink()
    (out / "best_accuracy.states").write_bytes(b"x")
    sel = resume_override_for(str(ck))
    assert sel["kind"] == "full"
    assert sel["override"] == {"Global.checkpoints": str(out / "best_accuracy")}


def test_recovery_stale_runs(orch_env):
    session = orch_env.session_factory()
    stale = TrainingRun(run_id="stale_run_1", kind="smoke", status="running",
                        run_dir=str(orch_env.tmp / "stale"))
    session.add(stale)
    session.commit()
    session.close()
    orch2 = TrainingOrchestrator(orch_env.settings, orch_env.session_factory)
    orch2._recover_stale_runs()
    run = orch2.get_run("stale_run_1")
    assert run.status == "failed"
    assert "interrupted" in run.error


def test_start_requires_created_state(orch_env):
    o = orch_env.orch
    run = o.create_run(kind="smoke")
    o.start_run(run.run_id)
    _wait_terminal(o, run.run_id)
    with pytest.raises(OrchestratorError, match="created"):
        o.start_run(run.run_id)


# --------------------------------------------------------------- preflight


def test_preflight_smoke_ok(orch_env):
    run = orch_env.orch.create_run(kind="smoke")
    report = orch_env.orch.preflight(run)
    assert report["ok"] is True, report
    names = {c["name"]: c for c in report["checks"]}
    for name in ("training_python", "paddle_installed", "repo", "gpu",
                 "base_model", "gpu_lock", "disk"):
        assert names[name]["ok"] is True, names[name]


def test_preflight_real_blocked_without_gates(orch_env):
    pseudo = TrainingRun(
        run_id="x", kind="real", status="created",
        base_model_name=TEST_REF["name"], dataset_id="nope",
        dataset_version="v1", overrides="{}", authorization="{}",
    )
    report = orch_env.orch.preflight(pseudo)
    assert report["ok"] is False
    names = {c["name"]: c for c in report["checks"]}
    assert names["authorization"]["ok"] is False
    assert names["dataset"]["ok"] is False


def test_preflight_batch_safety_warning(orch_env):
    run = orch_env.orch.create_run(
        kind="smoke",
        overrides={"Train.loader.batch_size_per_card": 8},
    )
    report = orch_env.orch.preflight(run)
    names = {c["name"]: c for c in report["checks"]}
    assert names["batch_safety"]["ok"] is False
    assert names["batch_safety"]["blocking"] is False
    assert report["ok"] is True  # warning only


# ------------------------------------------------------------- 05D export


def test_parse_pred_txt():
    p = Path(__file__).parent / "_tmp_pred.txt"
    p.write_text(
        "img1.png\t[{\"transcription\": \"\", \"points\": [[1, 2], [3, 4], [5, 2]]}]\n"
        "img2.png\t[]\n",
        encoding="utf-8",
    )
    try:
        res = _parse_pred_txt(p)
        assert len(res["img1.png"]) == 1
        assert res["img1.png"][0]["points"] == [[1, 2], [3, 4], [5, 2]]
        assert res["img2.png"] == []
    finally:
        p.unlink()


def test_resolve_checkpoint_prefers_best(orch_env):
    o = orch_env.orch
    run = o.create_run(kind="smoke")
    run_dir = Path(run.run_dir)
    (run_dir / "output" / "best_accuracy.pdparams").write_bytes(b"best")
    (run_dir / "output" / "latest.pdparams").write_bytes(b"latest")
    # Simulate post-discovery state (the orchestrator sets best_checkpoint
    # after a run completes; export relies on it).
    run.best_checkpoint = json.dumps(
        {"path": str(run_dir / "output" / "best_accuracy.pdparams")}
    )
    ck = resolve_checkpoint(run)
    assert ck.endswith("best_accuracy.pdparams")
    # explicit request wins
    assert resolve_checkpoint(run, str(run_dir / "output" / "latest.pdparams")) \
        .endswith("latest.pdparams")
    # no checkpoints → ExportError
    empty = TrainingRun(run_dir=str(orch_env.tmp / "nope"), best_checkpoint="{}")
    with pytest.raises(ExportError):
        resolve_checkpoint(empty)


def test_export_requires_completed_run(orch_env):
    from backend.training import export as exportmod

    run = orch_env.orch.create_run(kind="smoke")
    with pytest.raises(ExportError, match="completed"):
        exportmod.export_and_verify(orch_env.settings, run, None)


# -------------------------------------------------------------------- API


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    repo = _make_fake_repo(tmp_path)
    settings = _make_settings(tmp_path, repo)
    _write_test_base_model(settings)
    monkeypatch.setattr(base_models, "BASE_MODELS", [TEST_REF])
    app = create_app(settings)
    with TestClient(app) as c:
        c.app.state.training_manager.environment_report = (
            lambda force=False, max_age_s=0.0: json.loads(json.dumps(FAKE_ENV))
        )
        yield c


def test_health_and_presets(api_client):
    h = api_client.get("/api/health").json()
    assert h["phase"] == "phase-06"
    presets = api_client.get("/api/training/presets").json()
    keys = {e["key"] for e in presets["editable"]}
    assert "Global.epoch_num" in keys
    assert "Train.loader.batch_size_per_card" in keys
    unsupported = {u["key"] for u in presets["unsupported"]}
    assert "Global.distributed" in unsupported


def test_base_models_and_dataset_options(api_client):
    models = api_client.get("/api/training/base-models").json()
    assert models[0]["name"] == TEST_REF["name"]
    assert models[0]["status"] == "ok"
    assert api_client.get("/api/training/dataset-options").json() == []


def test_real_run_api_gated(api_client):
    r = api_client.post("/api/training/runs", json={"kind": "real"})
    assert r.status_code == 400
    r = api_client.post(
        "/api/training/runs",
        json={"kind": "real", "dataset_id": "d", "dataset_version": "v1",
              "authorization": {"authorized": True, "note": "x",
                                "geometry_review_confirmed": True}},
    )
    # dataset version does not exist → creation itself succeeds (gate is
    # enforced at preflight/start), OR fails here; both are acceptable as
    # long as it is not a 500.
    assert r.status_code in (200, 400)


def test_smoke_run_end_to_end_via_api(api_client):
    r = api_client.post("/api/training/smoke", json={})
    assert r.status_code == 200, r.text
    run_id = r.json()["run_id"]
    deadline = time.time() + 90
    detail = None
    while time.time() < deadline:
        detail = api_client.get(f"/api/training/runs/{run_id}").json()
        if detail["status"] in FINAL_STATES:
            break
        time.sleep(0.3)
    assert detail["status"] == "completed", detail.get("error")
    assert detail["test_only"] is True
    assert isinstance(detail["overrides"], dict)
    assert isinstance(detail["checkpoints"], list) and detail["checkpoints"]
    logs = api_client.get(
        f"/api/training/runs/{run_id}/logs?offset=0&limit=500"
    ).json()
    assert any("best metric" in l for l in logs["lines"])
    # export endpoint accepts the request (background; fake repo has no
    # export_model.py so the export itself will fail — we only assert the
    # API contract here)
    r2 = api_client.post(f"/api/training/runs/{run_id}/export-inference", json={})
    assert r2.status_code == 200 and r2.json()["started"] is True
    r3 = api_client.post(f"/api/training/runs/{run_id}/export-inference", json={})
    assert r3.status_code in (200, 409)  # second call may race the worker
    assert api_client.get("/api/training/runs/nope").status_code == 404