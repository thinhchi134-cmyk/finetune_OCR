"""Phase 06 B2 (REC fine-tune) tests: task-aware config generation, official
rec metric log lines, orchestrator rec gates + migration v6, and the rec
export MVP branch. All fake workers — no paddle, no GPU.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database.models import TrainingRun
from backend.database.session import Database
from backend.main import create_app
from backend.training import base_models, config_gen
from backend.training.export import ExportError, export_and_verify
from backend.training.logparser import parse_line
from backend.training.orchestrator import OrchestratorError, TrainingOrchestrator
from test_training import BASE_YML

REC_YML = """
Global:
  model_name: PP-OCRv5_server_rec
  character_dict_path: ./ppocr/utils/dict/ppocrv5_dict.txt
  use_space_char: true
  max_text_length: 25
  use_gpu: true
  epoch_num: 20
  save_model_dir: ./output/rec
  save_epoch_step: 500
  eval_batch_step: [0, 2000]
  calc_epoch_interval: 1
  print_batch_step: 10
  pretrained_model: null
  distributed: true
Architecture:
  model_type: rec
  algorithm: MultiHead
Train:
  dataset:
    name: SimpleDataSet
    data_dir: ./train_data
    label_file_list:
      - ./train_data/train.txt
  sampler:
    name: MultiScaleSampler
    scales: [[320, 32], [320, 48], [320, 64]]
    first_bs: 128
  loader:
    shuffle: true
    drop_last: true
    batch_size_per_card: 1
    num_workers: 0
Eval:
  dataset:
    name: SimpleDataSet
    data_dir: ./eval_data
    label_file_list:
      - ./eval_data/val.txt
  loader:
    batch_size_per_card: 1
    num_workers: 0
"""

TEST_REF_DET = {
    "name": "TEST_BASE_DET",
    "kind": "official_training_checkpoint",
    "filename": "test_base.pdparams",
    "task": "det",
    "url": "https://example.com/test_base.pdparams",
    "source_doc": "test",
    "expected_size_bytes": None,
    "expected_sha256": None,
}
TEST_REF_REC = {
    "name": "TEST_BASE_REC",
    "kind": "official_training_checkpoint",
    "filename": "test_base_rec.pdparams",
    "task": "rec",
    "url": "https://example.com/test_base_rec.pdparams",
    "source_doc": "test",
    "expected_size_bytes": None,
    "expected_sha256": None,
}

FAKE_EXPORT_TOOL = '''"""Fake official tools/export_model.py — writes dummy inference
artifacts so the orchestrator's export flow can be tested without paddle."""
import sys
from pathlib import Path

out_dir = ""
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "-o":
        for opt in args[i + 1:]:
            if opt.startswith("Global.save_inference_dir="):
                out_dir = opt.split("=", 1)[1]
if not out_dir:
    print("no save_inference_dir given", file=sys.stderr)
    sys.exit(2)
d = Path(out_dir)
d.mkdir(parents=True, exist_ok=True)
(d / "inference.pdiparams").write_bytes(b"fake-params" * 64)
(d / "inference.json").write_text('{"fake": true}', encoding="utf-8")
print("fake export ok")
'''


def _build_env(tmp_path: Path) -> Settings:
    """Fake repo with det base config + workspace-derived rec base config."""
    repo = tmp_path / "PaddleOCR"
    (repo / "tools").mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve().parent / "fake_training_worker.py",
                 repo / "tools" / "train.py")
    cfg_dir = repo / "configs" / "det" / "PP-OCRv5"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "PP-OCRv5_server_det.yml").write_text(BASE_YML, encoding="utf-8")
    ws = tmp_path / "ws"
    (ws / "configs").mkdir(parents=True)
    (ws / "configs" / "PP-OCRv5_server_rec_finetune.yml").write_text(
        REC_YML, encoding="utf-8"
    )
    settings = Settings(workspace=ws)
    settings.training.training_repo = str(repo)
    settings.training.training_python = sys.executable
    d = settings.base_models_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / TEST_REF_DET["filename"]).write_bytes(b"test-base-det")
    (d / TEST_REF_REC["filename"]).write_bytes(b"test-base-rec")
    return settings


@pytest.fixture()
def rec_env(tmp_path, monkeypatch):
    settings = _build_env(tmp_path)
    monkeypatch.setattr(
        base_models, "BASE_MODELS", [TEST_REF_DET, TEST_REF_REC]
    )
    return SimpleNamespace(settings=settings, repo=tmp_path / "PaddleOCR",
                           tmp=tmp_path)


@pytest.fixture()
def orch_env(tmp_path, monkeypatch):
    settings = _build_env(tmp_path)
    monkeypatch.setattr(
        base_models, "BASE_MODELS", [TEST_REF_DET, TEST_REF_REC]
    )
    database = Database(settings.db_path)
    database.init_db()
    orch = TrainingOrchestrator(settings, database.session_factory)
    orch.start()
    yield SimpleNamespace(orch=orch, settings=settings, tmp=tmp_path)
    orch.shutdown()


# ---------------------------------------------------------------- config_gen


def test_load_base_config_task_check(rec_env):
    cfg = config_gen.load_base_config(rec_env.settings, "rec")
    assert cfg["Architecture"]["model_type"] == "rec"
    assert cfg["Global"]["max_text_length"] == 25
    assert cfg["Train"]["sampler"]["first_bs"] == 128
    # model_type mismatch is detected on BOTH paths: a rec-typed file at the
    # det config location, and a det-typed file at the rec config location
    det_p = (
        rec_env.repo / "configs" / "det" / "PP-OCRv5" / "PP-OCRv5_server_det.yml"
    )
    det_p.write_text(REC_YML, encoding="utf-8")
    with pytest.raises(config_gen.ConfigGenError, match="not a det config"):
        config_gen.load_base_config(rec_env.settings, "det")
    rec_env.settings.rec_base_config_path.write_text(BASE_YML, encoding="utf-8")
    with pytest.raises(config_gen.ConfigGenError, match="not a rec config"):
        config_gen.load_base_config(rec_env.settings, "rec")
    with pytest.raises(config_gen.ConfigGenError, match="unknown fine-tuning task"):
        config_gen.load_base_config(rec_env.settings, "sar")


def test_generate_run_config_rec(rec_env):
    dict_p = rec_env.tmp / "character_dictionary.txt"
    dict_p.write_text("a\nb\n", encoding="utf-8")
    train_p = rec_env.tmp / "train.txt"
    train_p.write_text("images/t.png\tAB\n", encoding="utf-8")
    result = config_gen.generate_run_config(
        rec_env.settings,
        rec_env.tmp / "run1",
        {
            "Global.character_dict_path": str(dict_p),
            "Global.max_text_length": 64,
            "Global.epoch_num": 30,
            "Train.sampler.first_bs": 16,
            "Train.dataset.data_dir": str(rec_env.tmp),
            "Train.dataset.label_file_list": [str(train_p)],
        },
        task="rec",
    )
    assert result["task"] == "rec"
    assert result["n_overrides"] == 6
    cfg = yaml.safe_load(Path(result["run_config"]).read_text(encoding="utf-8"))
    assert cfg["Global"]["max_text_length"] == 64
    assert cfg["Global"]["character_dict_path"] == str(dict_p)
    assert cfg["Train"]["sampler"]["first_bs"] == 16
    assert cfg["Global"]["epoch_num"] == 30
    # preserved base copy is the workspace-derived file, never modified
    base_after = yaml.safe_load(
        Path(result["base_config_copy"]).read_text(encoding="utf-8")
    )
    assert base_after["Global"]["max_text_length"] == 25
    assert base_after["Train"]["sampler"]["first_bs"] == 128


def test_rec_only_overrides_rejected_on_det(rec_env):
    with pytest.raises(config_gen.ConfigGenError, match="not applicable to det runs"):
        config_gen.generate_run_config(
            rec_env.settings, rec_env.tmp / "rx", {"Train.sampler.first_bs": 16}
        )
    with pytest.raises(config_gen.ConfigGenError, match="not applicable to det runs"):
        config_gen.generate_run_config(
            rec_env.settings, rec_env.tmp / "rx", {"Global.max_text_length": 64}
        )


def test_first_bs_bounds(rec_env):
    for bad in (0, 129, "16", True):
        with pytest.raises(config_gen.ConfigGenError):
            config_gen.generate_run_config(
                rec_env.settings,
                rec_env.tmp / "rx",
                {"Train.sampler.first_bs": bad},
                task="rec",
            )


# ------------------------------------------------------------------ logparser


def test_logparser_rec_metric_lines():
    c = parse_line(
        "[2026-12-31 10:00:00] ppocr INFO: cur metric, acc: 0.857143, "
        "norm_edit_dis: 0.921053"
    )
    assert c["type"] == "eval"
    assert c["acc"] == pytest.approx(0.857143)
    assert c["norm_edit_dis"] == pytest.approx(0.921053)

    b = parse_line(
        "[2026-12-31 10:05:00] ppocr INFO: best metric, acc: 0.9, "
        "norm_edit_dis: 0.95, best_epoch: 12"
    )
    assert b["type"] == "best"
    assert b["acc"] == pytest.approx(0.9)
    assert b["norm_edit_dis"] == pytest.approx(0.95)
    assert b["best_epoch"] == 12
    assert isinstance(b["best_epoch"], int)

    # det-shaped lines keep their fixed typed parsing (regression guard: the
    # generic pair parser must not hijack them)
    d = parse_line(
        "[2026-12-30 10:44:08] ppocr INFO: best metric, hmean: 0, "
        "is_float16: False, precision: 0, recall: 0.0, "
        "fps: 11.015119085448964, best_epoch: 1"
    )
    assert d["type"] == "best"
    assert d["hmean"] == 0.0
    assert d["is_float16"] is False
    e = parse_line(
        "[2026-12-30 10:44:07] ppocr INFO: cur metric, precision: 0, "
        "recall: 0.0, hmean: 0, fps: 11.015119085448964"
    )
    assert e["type"] == "eval"
    assert "acc" not in e


def test_logparser_rec_progress_line():
    """Real rec progress line from the first production rec run (2026-12-31):
    fields between ``lr:`` and ``loss:`` (acc/norm_edit_dis/CTCLoss/NRTRLoss)
    must not break parsing, and the bare ``loss:`` must not match inside
    ``CTCLoss:`` (pre-fix the whole line parsed as None → UI stuck at
    epoch 0 / 'preflight' while training ran)."""
    p = parse_line(
        "[2026-12-31 17:01:07] ppocr INFO: epoch: [7/200], global_step: 50, "
        "lr: 0.000500, acc: 0.000000, norm_edit_dis: 0.169549, "
        "CTCLoss: 58.382170, NRTRLoss: 2.921765, loss: 61.439655, "
        "avg_reader_cost: 0.04491 s, avg_batch_cost: 10.42978 s, "
        "avg_samples: 95.9, ips: 9.19482 samples/s, eta: 5:37:38, "
        "max_mem_reserved: 15415 MB, max_mem_allocated: 13656 MB"
    )
    assert p is not None
    assert p["type"] == "progress"
    assert (p["epoch"], p["total_epochs"]) == (7, 200)
    assert p["loss"] == pytest.approx(61.439655)  # NOT CTCLoss 58.382170
    assert p["ips"] == pytest.approx(9.19482)
    assert p["eta"] == "5:37:38"
    assert p["max_mem_reserved_mib"] == 15415
    assert p["max_mem_allocated_mib"] == 13656


# -------------------------------------------------------------- orchestrator


def test_create_run_rec_gates(orch_env):
    o = orch_env.orch
    with pytest.raises(OrchestratorError, match="rec smoke runs are not supported"):
        o.create_run(kind="smoke", task="rec")
    with pytest.raises(OrchestratorError, match="task must be"):
        o.create_run(kind="smoke", task="sar")
    with pytest.raises(OrchestratorError, match="not applicable to det runs"):
        o.create_run(
            kind="real",
            task="det",
            dataset_id="d1",
            dataset_version="v1",
            overrides={"Train.sampler.first_bs": 16},
            authorization={"authorized": True, "note": "x",
                           "geometry_review_confirmed": True},
        )
    dict_p = orch_env.tmp / "character_dictionary.txt"
    dict_p.write_text("a\n", encoding="utf-8")
    run = o.create_run(
        kind="real",
        task="rec",
        dataset_id="d1",
        dataset_version="v2",
        overrides={"Train.sampler.first_bs": 16,
                   "Global.character_dict_path": str(dict_p),
                   "Global.max_text_length": 64,
                   "Global.epoch_num": 30},
        authorization={"authorized": True, "note": "rec finetune",
                       "geometry_review_confirmed": True},
    )
    assert run.task == "rec"
    assert run.kind == "real"
    assert run.test_only is False
    assert run.base_model_name == "TEST_BASE_REC"
    ov = json.loads(run.overrides)
    assert ov["Train.sampler.first_bs"] == 16
    assert ov["Global.epoch_num"] == 30


def test_smoke_run_task_defaults_det(orch_env):
    run = orch_env.orch.create_run(kind="smoke")
    assert run.task == "det"


# --------------------------------------------------------------------- export


def _make_standalone_run(tmp_path: Path, name: str, task: str,
                         test_only: bool = False) -> TrainingRun:
    run_dir = tmp_path / name
    (run_dir / "output").mkdir(parents=True)
    (run_dir / "config_run.yml").write_text(
        yaml.safe_dump({"Global": {"epoch_num": 1}}), encoding="utf-8"
    )
    (run_dir / "output" / "latest.pdparams").write_bytes(b"fake-ckpt" * 32)
    return TrainingRun(
        run_id=f"{name}_id",
        kind="real",
        task=task,
        status="completed",
        test_only=test_only,
        run_dir=str(run_dir),
        best_checkpoint="",
        overrides="{}",
        authorization="{}",
        dataset_id="",
        dataset_version="",
    )


def _install_fake_export_tool(repo: Path) -> None:
    tool = repo / "tools"
    tool.mkdir(parents=True, exist_ok=True)
    (tool / "export_model.py").write_text(FAKE_EXPORT_TOOL, encoding="utf-8")


def test_export_rec_branch_artifacts_only(rec_env, tmp_path):
    _install_fake_export_tool(rec_env.repo)
    run = _make_standalone_run(tmp_path / "run_rec", "run_rec", "rec")
    report = export_and_verify(rec_env.settings, run, None)
    assert report["task"] == "rec"
    assert report["status"] == "ok"
    assert report["inference_verification"].startswith("skipped")
    assert report["n_fixtures"] == 0
    assert "infer_step" not in report  # det inference verification not run
    assert any(
        a["path"].endswith("inference.pdiparams") for a in report["artifacts"]
    )
    persisted = json.loads(
        (Path(run.run_dir) / "export" / "export_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert persisted["status"] == "ok"
    assert not (Path(run.run_dir) / "export" / "TEST_ONLY.txt").exists()


def test_export_rec_test_only_marks_artifacts(rec_env, tmp_path):
    _install_fake_export_tool(rec_env.repo)
    run = _make_standalone_run(tmp_path / "run_rec2", "run_rec2", "rec",
                               test_only=True)
    report = export_and_verify(rec_env.settings, run, None)
    assert report["status"] == "ok"
    assert (Path(run.run_dir) / "export" / "TEST_ONLY.txt").is_file()


def test_export_det_branch_still_requires_fixtures(rec_env, tmp_path):
    _install_fake_export_tool(rec_env.repo)
    run = _make_standalone_run(tmp_path / "run_det", "run_det", "det")
    with pytest.raises(ExportError, match="no fixture images"):
        export_and_verify(rec_env.settings, run, None)


# ------------------------------------------------------------------------ API


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    settings = _build_env(tmp_path)
    monkeypatch.setattr(
        base_models, "BASE_MODELS", [TEST_REF_DET, TEST_REF_REC]
    )
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def test_api_presets_expose_rec_knobs(api_client):
    schema = api_client.get("/api/training/presets").json()
    editable = {e["key"]: e for e in schema["editable"]}
    assert editable["Train.sampler.first_bs"]["tasks"] == ["rec"]
    # dict + max_text_length are SYSTEM keys (injected per run from the
    # dataset version's own character_dictionary.txt), not user-editable
    system = set(schema["system"])
    assert "Global.character_dict_path" in system
    assert "Global.max_text_length" in system
    assert "Global.distributed" in {u["key"] for u in schema["unsupported"]}


def test_api_preflight_rejects_rec_smoke(api_client):
    r = api_client.post(
        "/api/training/preflight", json={"kind": "smoke", "task": "rec",
                                         "overrides": {}}
    )
    assert r.status_code == 400
    assert "smoke runs are not supported" in r.json()["detail"]


def test_api_preflight_rejects_unknown_task(api_client):
    r = api_client.post(
        "/api/training/preflight", json={"kind": "smoke", "task": "sar",
                                         "overrides": {}}
    )
    assert r.status_code == 400


# ------------------------------------------------------------- task="both"

FAKE_ENV = {
    "training_python": {
        "python": "3.12.10",
        "executable": sys.executable,
        "packages": {"paddlepaddle-gpu": "3.2.2"},
    },
    "gpu": {
        "gpus": [{"name": "FakeGPU 8GB", "driver_version": "1.0",
                  "mem_total_mib": 8192, "mem_used_mib": 100,
                  "mem_free_mib": 8000, "compute_cap": "8.6"}]
    },
    "repo": {"exists": True, "commit": "fake0000", "tag": "v3.8.0",
             "base_config_exists": True},
    "disk": {"path": "ws", "total_bytes": 1024**3, "free_bytes": 100 * 1024**3},
    "warnings": [],
}

AUTH = {"authorized": True, "note": "train both (det+rec) test",
        "geometry_review_confirmed": True}


def _quiet_manager(api_client, monkeypatch):
    """Prevent the queue loop from really executing runs in tests."""
    tm = api_client.app.state.training_manager
    monkeypatch.setattr(
        tm, "environment_report",
        lambda force=False, max_age_s=0.0: json.loads(json.dumps(FAKE_ENV)),
    )
    monkeypatch.setattr(tm, "_execute", lambda run_id: None)
    return tm


def test_api_create_both_pair(api_client, monkeypatch):
    _quiet_manager(api_client, monkeypatch)
    r = api_client.post(
        "/api/training/runs",
        json={"kind": "real", "task": "both", "dataset_id": "d1",
              "dataset_version": "v2", "authorization": AUTH,
              "overrides": {"Global.epoch_num": 30,
                            "Train.sampler.first_bs": 16,
                            "Train.loader.batch_size_per_card": 2}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["started"] is True
    runs = body["runs"]
    assert [x["task"] for x in runs] == ["det", "rec"]
    # auto-started → queued (the sequential loop would run det first, rec
    # second; _execute is stubbed so they stay queued)
    assert all(x["status"] == "queued" for x in runs)
    # override split: rec-only keys go to the rec run only
    det = api_client.get(f"/api/training/runs/{runs[0]['run_id']}").json()
    rec = api_client.get(f"/api/training/runs/{runs[1]['run_id']}").json()
    assert "Train.sampler.first_bs" not in det["overrides"]
    assert det["overrides"]["Global.epoch_num"] == 30
    assert det["overrides"]["Train.loader.batch_size_per_card"] == 2
    assert rec["overrides"]["Train.sampler.first_bs"] == 16
    assert rec["overrides"]["Global.epoch_num"] == 30
    # shared dataset/authorization
    for d in (det, rec):
        assert d["dataset_id"] == "d1"
        assert d["dataset_version"] == "v2"


def test_api_create_both_rejects_smoke(api_client):
    r = api_client.post(
        "/api/training/runs", json={"kind": "smoke", "task": "both"}
    )
    assert r.status_code == 400
    assert "kind='real'" in r.json()["detail"]


def test_api_create_both_rejects_resume(api_client, monkeypatch):
    _quiet_manager(api_client, monkeypatch)
    r = api_client.post(
        "/api/training/runs",
        json={"kind": "real", "task": "both", "dataset_id": "d1",
              "dataset_version": "v2", "authorization": AUTH,
              "resumed_from": "run_old"},
    )
    assert r.status_code == 400
    assert "resume" in r.json()["detail"]


def test_api_preflight_both_merges_checks(api_client, monkeypatch):
    _quiet_manager(api_client, monkeypatch)
    r = api_client.post(
        "/api/training/preflight",
        json={"kind": "real", "task": "both", "dataset_id": "d1",
              "dataset_version": "v2", "authorization": AUTH,
              "overrides": {"Train.sampler.first_bs": 16}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert isinstance(body["ok"], bool)
    names = [c["name"] for c in body["checks"]]
    assert any(n.startswith("det:") for n in names)
    assert any(n.startswith("rec:") for n in names)
    # rec preflight checks the rec labels + dict; det checks det labels
    rec_names = {n for n in names if n.startswith("rec:")}
    det_names = {n for n in names if n.startswith("det:")}
    assert "rec:dataset" in rec_names and "det:dataset" in det_names
    # dataset d1 does not exist in the DB → both dataset checks fail → ok False
    assert body["ok"] is False


def test_api_preflight_both_rejects_smoke(api_client):
    r = api_client.post(
        "/api/training/preflight",
        json={"kind": "smoke", "task": "both", "overrides": {}},
    )
    assert r.status_code == 400
    assert "det-only" in r.json()["detail"]