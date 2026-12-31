"""Phase 06D tests: evaluation orchestration lifecycle, gating, GPU lock,
recovery, error review, hard-case export and the evaluation API — all with
a fake evaluation worker (``fake_eval_worker.py``; no paddle, no GPU).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database.models import (
    Dataset,
    DatasetVersion,
    EvaluationRun,
    Image,
    OcrJob,
    Project,
    TrainingRun,
)
from backend.database.session import Database
from backend.evaluation import contracts
from backend.evaluation.orchestrator import (
    WORKER_STAGES,
    EvaluationOrchestrator,
    OrchestratorError,
)
from backend.main import create_app
from backend.services.ocr_jobs import OcrJobManager
from backend.training import base_models
from backend.training.gpulock import GpuLock

FAKE_EVAL_WORKER = Path(__file__).resolve().parent / "fake_eval_worker.py"

FAKE_ENV = {
    "training_python": {
        "python": "3.12.10",
        "executable": sys.executable,
        "packages": {"paddlepaddle-gpu": "3.2.2", "lmdb": "3.0.0"},
    },
    "gpu": {
        "gpus": [
            {"name": "FakeGPU 8GB", "driver_version": "1.0",
             "mem_total_mib": 8192, "mem_used_mib": 100,
             "mem_free_mib": 8000, "compute_cap": "8.6"}
        ]
    },
    "repo": {"exists": True, "commit": "fake0000", "tag": "v3.8.0",
             "base_config_exists": True},
    "disk": {"path": "ws", "total_bytes": 1024**3,
             "free_bytes": 100 * 1024**3},
    "warnings": [],
}

VAL_IMAGES = ("img_a.png", "img_b.png")
TEST_IMAGE = "img_t.png"
GT_POLY = [[5, 5], [40, 5], [40, 20], [5, 20]]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_png(path: Path, w: int = 64, h: int = 48) -> None:
    from PIL import Image as PILImage

    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (w, h), (255, 255, 255)).save(path)


def _make_dataset(tmp_path: Path, database: Database) -> str:
    """Minimal eligible dataset version: 2 val images + 1 test image."""
    session = database.session()
    try:
        ds = Dataset(name="EvalDS")
        session.add(ds)
        session.flush()
        ddir = tmp_path / "datasets" / "evalds"
        det = ddir / "det"
        (det / "images").mkdir(parents=True)
        for name in (*VAL_IMAGES, TEST_IMAGE):
            _make_png(det / "images" / name)
        polys = json.dumps([{"transcription": "ABC", "points": GT_POLY}])
        (det / "val.txt").write_text(
            "\n".join(f"images/{n}\t{polys}" for n in VAL_IMAGES) + "\n",
            encoding="utf-8")
        (det / "test.txt").write_text(
            f"images/{TEST_IMAGE}\t{polys}\n", encoding="utf-8")
        checksums = {
            **{f"det/val.txt": _sha(det / "val.txt")},
            "det/test.txt": _sha(det / "test.txt"),
            **{f"det/images/{n}": _sha(det / "images" / n)
               for n in (*VAL_IMAGES, TEST_IMAGE)},
        }
        (ddir / "checksums.json").write_text(
            json.dumps(checksums), encoding="utf-8")
        (ddir / "split_manifest.json").write_text(json.dumps({
            "train": ["images/img_tr.png"],
            "val": [f"images/{n}" for n in VAL_IMAGES],
            "test": [f"images/{TEST_IMAGE}"],
        }), encoding="utf-8")
        ver = DatasetVersion(dataset_id=ds.id, version_label="v1",
                             dataset_dir=str(ddir), validation_report="{}",
                             config="{}")
        session.add(ver)
        session.commit()
        return ds.id
    finally:
        session.close()


def _make_ft_model(settings: Settings, database: Database,
                   run_id: str = "ft_run1") -> str:
    """A discoverable Phase-05-style exported inference model."""
    rdir = settings.training_runs_dir / run_id
    inf = rdir / "export" / "inference_model"
    inf.mkdir(parents=True)
    (inf / "inference.json").write_text("{}", encoding="utf-8")
    (inf / "inference.pdiparams").write_bytes(b"fake-weights")
    (inf / "inference.yml").write_text("model_name: fake_det\n",
                                       encoding="utf-8")
    (rdir / "export" / "export_report.json").write_text(json.dumps(
        {"checkpoint": {"path": str(rdir / "output" / "best_accuracy.pdparams"),
                        "sha256": "0" * 64}}), encoding="utf-8")
    (rdir / "output").mkdir(parents=True, exist_ok=True)
    (rdir / "output" / "best_accuracy.pdparams").write_bytes(b"ckpt")
    session = database.session()
    try:
        # trained on a DIFFERENT dataset → independent (not contaminated)
        session.add(TrainingRun(run_id=run_id, run_dir=str(rdir),
                                kind="smoke", test_only=True,
                                dataset_id="other-dataset",
                                dataset_version="vOther"))
        session.commit()
    finally:
        session.close()
    return f"ft:{run_id}"


def _make_settings(tmp_path: Path) -> Settings:
    settings = Settings(workspace=tmp_path / "ws")
    settings.training.training_python = sys.executable
    return settings


def _cfg(env, **kw) -> contracts.EvalConfig:
    base = dict(
        dataset_id=env.dataset_id, dataset_version="v1", partition="val",
        mode="A",
        models=[contracts.ModelSelection(model_id=env.model_id)],
        baseline_model_id=env.model_id,
    )
    base.update(kw)
    return contracts.EvalConfig(**base)


def _wait_terminal(orch: EvaluationOrchestrator, run_id: str,
                   timeout: float = 60.0) -> EvaluationRun:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = orch.get_run(run_id)
        if run is not None and run.status in contracts.FINAL_STATES:
            return run
        time.sleep(0.2)
    run = orch.get_run(run_id)
    raise AssertionError(
        f"run {run_id} not terminal in {timeout}s "
        f"(status={run.status if run else '?'})")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    monkeypatch.setattr(base_models, "BASE_MODELS", [])
    monkeypatch.delenv("FAKE_EVAL_MODE", raising=False)
    database = Database(settings.db_path)
    database.init_db()
    dataset_id = _make_dataset(tmp_path, database)
    model_id = _make_ft_model(settings, database)
    orch = EvaluationOrchestrator(settings, database.session_factory,
                                  worker_script=FAKE_EVAL_WORKER)
    monkeypatch.setattr(
        orch, "environment_report",
        lambda force=False, max_age_s=0.0: json.loads(json.dumps(FAKE_ENV)),
    )
    orch.start()
    yield SimpleNamespace(orch=orch, settings=settings, database=database,
                          dataset_id=dataset_id, model_id=model_id,
                          tmp=tmp_path)
    orch.shutdown()


# ------------------------------------------------------------- validation


def test_create_run_validation(env):
    o = env.orch
    with pytest.raises(OrchestratorError):
        o.create_run(_cfg(env, models=[]))
    with pytest.raises(OrchestratorError, match="authorization"):
        o.create_run(_cfg(env, partition="test"))
    with pytest.raises(OrchestratorError, match="authorization"):
        o.create_run(_cfg(env, partition="test",
                          test_authorization={"authorized": True,
                                              "note": "  "}))
    with pytest.raises(OrchestratorError, match="unknown model"):
        o.create_run(_cfg(env,
                          models=[contracts.ModelSelection(model_id="ft:nope")],
                          baseline_model_id="ft:nope"))
    run = o.create_run(_cfg(env))
    assert run["run_id"].startswith("eval_")
    row = o.get_run(run["run_id"])
    assert Path(row.run_dir).is_dir()
    assert json.loads(row.models)[0]["model_id"] == env.model_id


def test_test_partition_with_authorization_passes_validation(env):
    o = env.orch
    cfg = _cfg(env, partition="test",
               test_authorization={"authorized": True, "note": "holdout ok"})
    run = o.create_run(cfg)
    final = _wait_terminal(o, run["run_id"])
    assert final.status == "completed"
    assert final.partition == "test"


# -------------------------------------------------------------- lifecycle


def test_lifecycle_completed(env):
    o = env.orch
    run = o.create_run(_cfg(env))
    final = _wait_terminal(o, run["run_id"])
    assert final.status == "completed"
    assert final.finished_at is not None
    detail = o.run_detail(run["run_id"])
    assert detail["metrics_summary"]["complete"] is True
    assert detail["metrics_summary"]["models"][0]["model_id"] == env.model_id
    assert detail["events"]
    assert detail["config"]["partition"] == "val"

    run_dir = Path(final.run_dir)
    assert (run_dir / "evaluation_report.json").is_file()
    assert (run_dir / "eval_config.json").is_file()
    assert (run_dir / "preflight.json").is_file()
    assert (run_dir / "prepare_report.json").is_file()
    assert (run_dir / "evaluation.log").is_file()

    arts = {a["path"] for a in o.run_artifacts(run["run_id"])}
    assert any(p.startswith("models/") and p.endswith("error_registry.json")
               for p in arts)
    assert any("overlays/img_a/01_ground_truth.png" in p for p in arts)

    # error registry + human review (spec §23)
    errs = o.run_errors(run["run_id"])
    assert errs and errs[0]["review_status"] == "pending"
    eid = errs[0]["error_id"]
    label = contracts.FP_REVIEW_TAXONOMY[0]
    reviewed = o.review_error(run["run_id"], env.model_id, eid, [label],
                              note="checked")
    assert reviewed["review_status"] == "reviewed"
    assert reviewed["review_labels"] == [label]
    assert len(reviewed["review_history"]) == 1
    with pytest.raises(OrchestratorError, match="unknown review label"):
        o.review_error(run["run_id"], env.model_id, eid, ["not_a_label"])
    o.review_error(run["run_id"], env.model_id, eid, [], note="reopened")
    again = next(e for e in o.run_errors(run["run_id"])
                 if e["error_id"] == eid)
    assert len(again["review_history"]) == 2  # history preserved

    # hard-case export (spec §23)
    exp = o.export_hard_cases(run["run_id"], fmt="csv")
    assert exp["count"] == 1 and Path(exp["path"]).is_file()
    exp_json = o.export_hard_cases(run["run_id"], fmt="json")
    assert Path(exp_json["path"]).is_file()

    # per-image gallery + overlays
    imgs = o.run_images(run["run_id"])
    assert {i["image_id"] for i in imgs} == set(VAL_IMAGES)
    assert len(imgs[0]["overlays"]) == 6
    # only the selected model appears
    assert all(i["model_id"] == env.model_id for i in imgs)

    # logs
    logs = o.logs_tail(run["run_id"])
    assert logs["total_lines"] > 0 and logs["eof"] is True

    # progress snapshot reflects the terminal stage
    prog = o.progress_snapshot(run["run_id"])
    assert prog["stage"] == "completed"
    assert prog["processed"] == prog["total"] == len(VAL_IMAGES)

    # compare with itself
    cmp = o.compare_runs(run["run_id"], run["run_id"])
    assert cmp["compatible"] is True and cmp["same_config_hash"] is True


def test_worker_failure(env, monkeypatch):
    monkeypatch.setenv("FAKE_EVAL_MODE", "fail")
    o = env.orch
    run = o.create_run(_cfg(env))
    final = _wait_terminal(o, run["run_id"])
    assert final.status == "failed"
    assert "exit code 1" in (final.error or "")
    logs = o.logs_tail(run["run_id"])["lines"]
    assert any("injected failure" in line for line in logs)


def test_cancel(env, monkeypatch):
    monkeypatch.setenv("FAKE_EVAL_MODE", "slow")
    o = env.orch
    run = o.create_run(_cfg(env))
    deadline = time.time() + 30
    while time.time() < deadline:
        r = o.get_run(run["run_id"])
        if r.status == "evaluating":
            break
        time.sleep(0.2)
    else:
        pytest.fail("worker never reached evaluating")
    o.cancel(run["run_id"])
    final = _wait_terminal(o, run["run_id"], timeout=60)
    assert final.status == "cancelled"
    assert (Path(final.run_dir) / "CANCEL").exists()
    with pytest.raises(OrchestratorError, match="cannot cancel"):
        o.cancel(run["run_id"])


# ------------------------------------------------------------ GPU lock (§25)


def test_gpu_lock_blocks_evaluation(env):
    o = env.orch
    lock = GpuLock(env.settings.training_runs_dir / ".gpu_lock")
    ok, _ = lock.acquire("training-run-x", os.getpid())
    assert ok
    try:
        run = o.create_run(_cfg(env))
        final = _wait_terminal(o, run["run_id"], timeout=30)
        assert final.status == "failed"
        assert "GPU lock held" in (final.error or "")
    finally:
        lock.release("training-run-x")


def test_ocr_jobs_wait_on_gpu_lock(env):
    mgr = OcrJobManager(env.settings, env.database.session_factory)
    lock = GpuLock(env.settings.training_runs_dir / ".gpu_lock")
    session = env.database.session()
    try:
        proj = Project(name="P")
        session.add(proj)
        session.flush()
        img = Image(project_id=proj.id, filename="a.png", stored_path="a.png",
                    sha256="0" * 64, width=10, height=10)
        session.add(img)
        session.flush()
        session.add(OcrJob(id="j1", project_id=proj.id, image_id=img.id,
                           status="queued"))
        session.add(OcrJob(id="j2", project_id=proj.id, image_id=img.id,
                           status="cancelled"))
        session.commit()
    finally:
        session.close()

    # Held lock + queued job → the gate waits; releasing lets it in.
    result: dict = {}

    def _acquire_j1():
        result["v"] = mgr._acquire_gpu_lock("ocr:j1", "j1")

    ok, _ = lock.acquire("eval-some-run", os.getpid())
    assert ok
    t = threading.Thread(target=_acquire_j1, daemon=True)
    t.start()
    time.sleep(1.0)
    assert "v" not in result  # still waiting for the GPU lock
    lock.release("eval-some-run")
    t.join(timeout=10)
    assert result.get("v") is True
    lock.release("ocr:j1")

    # Cancelled job → the gate must not run the job (returns False).
    result2: dict = {}

    def _acquire_j2():
        result2["v"] = mgr._acquire_gpu_lock("ocr:j2", "j2")

    t = threading.Thread(target=_acquire_j2, daemon=True)
    t.start()
    t.join(timeout=10)
    assert result2.get("v") is False


# --------------------------------------------------------------- recovery


def test_recovery_after_restart(env):
    session = env.database.session()
    try:
        row = EvaluationRun(run_id="eval_stale_1", status="evaluating",
                            dataset_id=env.dataset_id,
                            run_dir=str(env.tmp / "stale"))
        session.add(row)
        session.commit()
        pk = row.id
    finally:
        session.close()
    o2 = EvaluationOrchestrator(env.settings, env.database.session_factory,
                                worker_script=FAKE_EVAL_WORKER)
    o2.start()
    time.sleep(0.5)
    session = env.database.session()
    try:
        row = session.get(EvaluationRun, pk)
        assert row.status == "failed"
        assert "interrupted" in (row.error or "")
    finally:
        session.close()
    o2.shutdown()


# ---------------------------------------------------------- path guards


def test_traversal_guard(env):
    o = env.orch
    run = o.create_run(_cfg(env))
    _wait_terminal(o, run["run_id"])
    with pytest.raises(OrchestratorError):
        o.run_file(run["run_id"], "../../secret.txt")
    with pytest.raises(OrchestratorError):
        o.run_file(run["run_id"], "nope/missing.png")
    p = o.run_file(run["run_id"], "evaluation_report.json")
    assert p.is_file()


# ------------------------------------------------------------------ API


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    monkeypatch.setattr(base_models, "BASE_MODELS", [])
    monkeypatch.delenv("FAKE_EVAL_MODE", raising=False)
    database = Database(settings.db_path)
    database.init_db()
    dataset_id = _make_dataset(tmp_path, database)
    model_id = _make_ft_model(settings, database)
    app = create_app(settings)
    with TestClient(app) as c:
        em = c.app.state.evaluation_manager
        monkeypatch.setattr(em, "worker_script", FAKE_EVAL_WORKER)
        monkeypatch.setattr(
            em, "environment_report",
            lambda force=False, max_age_s=0.0: json.loads(json.dumps(FAKE_ENV)),
        )
        yield SimpleNamespace(client=c, dataset_id=dataset_id,
                              model_id=model_id)


def test_api_smoke(api_client):
    c = api_client.client
    cap = c.get("/api/evaluation/capabilities").json()
    assert cap["worker_script_exists"] is True

    ds = c.get("/api/evaluation/datasets").json()
    assert ds and ds[0]["dataset_id"] == api_client.dataset_id
    assert ds[0]["det_val_lines"] == len(VAL_IMAGES)

    models = c.get("/api/evaluation/models").json()
    assert any(m["model_id"] == api_client.model_id for m in models)

    r = c.post("/api/evaluation/runs", json={
        "dataset_id": api_client.dataset_id, "dataset_version": "v1",
        "partition": "val", "mode": "A",
        "models": [{"model_id": api_client.model_id}],
        "baseline_model_id": api_client.model_id,
    })
    assert r.status_code == 200
    run_id = r.json()["run_id"]

    status = ""
    deadline = time.time() + 60
    while time.time() < deadline:
        status = c.get(f"/api/evaluation/runs/{run_id}").json()["status"]
        if status in contracts.FINAL_STATES:
            break
        time.sleep(0.3)
    assert status == "completed"

    m = c.get(f"/api/evaluation/runs/{run_id}/metrics").json()
    assert m["complete"] is True

    errs = c.get(f"/api/evaluation/runs/{run_id}/errors").json()
    assert errs
    r = c.post(f"/api/evaluation/runs/{run_id}/errors/review", json={
        "model_id": api_client.model_id, "error_id": errs[0]["error_id"],
        "labels": [contracts.FP_REVIEW_TAXONOMY[1]], "note": "via api"})
    assert r.status_code == 200
    assert r.json()["review_status"] == "reviewed"

    exp = c.post(f"/api/evaluation/runs/{run_id}/export-hard-cases",
                 json={"format": "json"})
    assert exp.status_code == 200 and exp.json()["count"] == 1

    arts = c.get(f"/api/evaluation/runs/{run_id}/artifacts").json()
    assert arts

    ok_file = c.get(f"/api/evaluation/runs/{run_id}/file",
                    params={"rel": "evaluation_report.json"})
    assert ok_file.status_code == 200
    bad_file = c.get(f"/api/evaluation/runs/{run_id}/file",
                     params={"rel": "../secret.txt"})
    assert bad_file.status_code == 404

    # validation errors surface as 400
    r = c.post("/api/evaluation/runs", json={
        "dataset_id": api_client.dataset_id, "dataset_version": "v1",
        "models": []})
    assert r.status_code == 400
    r = c.post("/api/evaluation/runs", json={
        "dataset_id": api_client.dataset_id, "dataset_version": "v1",
        "partition": "test", "models": [{"model_id": api_client.model_id}],
        "baseline_model_id": api_client.model_id})
    assert r.status_code == 400
    assert c.get("/api/evaluation/runs/eval_nope").status_code == 404


def test_api_test_partition_requires_authorization(api_client):
    c = api_client.client
    r = c.post("/api/evaluation/runs", json={
        "dataset_id": api_client.dataset_id, "dataset_version": "v1",
        "partition": "test",
        "models": [{"model_id": api_client.model_id}],
        "baseline_model_id": api_client.model_id,
        "test_authorization": {"authorized": True, "note": "holdout run"},
    })
    assert r.status_code == 200
    run_id = r.json()["run_id"]
    deadline = time.time() + 60
    status = ""
    while time.time() < deadline:
        status = c.get(f"/api/evaluation/runs/{run_id}").json()["status"]
        if status in contracts.FINAL_STATES:
            break
        time.sleep(0.3)
    assert status == "completed"

def test_prepare_export_single_o_flag(tmp_path, monkeypatch):
    """D6-13 regression: the official ArgsParser declares `-o` with nargs="+"
    — passing TWO separate -o flags makes argparse keep only the LAST one,
    silently dropping Global.save_inference_dir (export then crashes with
    save_path=None). prepare must put all overrides under a single -o."""
    from backend.evaluation import prepare

    ckpt = tmp_path / "ckpt.pdparams"
    ckpt.write_bytes(b"weights")
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "export_model.py").write_text("", encoding="utf-8")
    cfg_rel = "configs/det/PP-OCRv5/PP-OCRv5_server_det.yml"
    cfg = repo / cfg_rel
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("Global:\n  save_inference_dir: null\n", encoding="utf-8")

    settings = Settings(workspace=tmp_path / "ws")
    settings.training.training_python = "fakepython"
    settings.training.training_repo = str(repo)

    captured: dict = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        prepared = Path(cmd[5].split("=", 1)[1])
        prepared.mkdir(parents=True, exist_ok=True)
        (prepared / "inference.json").write_text("{}", encoding="utf-8")
        (prepared / "inference.pdiparams").write_bytes(b"x")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(prepare.subprocess, "run", fake_run)
    model = {
        "model_id": "pretrained:TEST_DET",
        "kind": "official_pretrained_checkpoint",
        "source_checkpoint": str(ckpt),
        "source_sha256": "abc123",
        "inference_artifact_paths": {},
    }
    res = prepare.ensure_inference_model(settings, model)
    assert res["status"] == "ok", res
    cmd = captured["cmd"]
    assert cmd.count("-o") == 1, f"expected a single -o flag: {cmd}"
    i = cmd.index("-o")
    assert cmd[i + 1].startswith("Global.save_inference_dir="), cmd[i + 1]
    assert cmd[i + 2].startswith("Global.pretrained_model="), cmd[i + 2]
