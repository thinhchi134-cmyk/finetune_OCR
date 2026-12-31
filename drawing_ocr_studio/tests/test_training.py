"""Phase 05A unit tests: environment probes, base-model verification,
run-config generation and run-directory scaffolding.

Hermetic: a fake pinned-repo fixture stands in for the real PaddleOCR clone;
no GPU training is executed here (05B smoke covers the real stack).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from backend.config import Settings
from backend.training import base_models, config_gen, environment, runs

BASE_YML = """
Global:
  model_name: PP-OCRv5_server_det
  use_gpu: true
  epoch_num: 500
  save_model_dir: ./output
  save_epoch_step: 10
  eval_batch_step: [0, 1500]
  print_batch_step: 10
  pretrained_model: null
  distributed: true
Architecture:
  model_type: det
  algorithm: DB
  Backbone:
    name: PPHGNetV2_B4
Train:
  dataset:
    name: SimpleDataSet
    data_dir: ./train_data
    label_file_list:
      - ./train_data/train.txt
    transforms:
    - MakeBorderMap:
        total_epoch: 500
  loader:
    shuffle: true
    drop_last: false
    batch_size_per_card: 8
    num_workers: 8
Eval:
  dataset:
    name: SimpleDataSet
    data_dir: ./eval_data
    label_file_list:
      - ./eval_data/eval.txt
  loader:
    batch_size_per_card: 1
    num_workers: 1
"""


@pytest.fixture()
def env(tmp_path):
    repo = tmp_path / "PaddleOCR"
    cfg_dir = repo / "configs" / "det" / "PP-OCRv5"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "PP-OCRv5_server_det.yml").write_text(BASE_YML, encoding="utf-8")
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "train_label.txt").write_text("images/a.png\t[]\n", encoding="utf-8")
    (data / "eval_label.txt").write_text("images/a.png\t[]\n", encoding="utf-8")
    settings = Settings(workspace=tmp_path / "ws")
    settings.training.training_repo = str(repo)
    settings.training.training_python = sys.executable
    return SimpleNamespace(settings=settings, repo=repo, data=data, tmp=tmp_path)


# ---------------------------------------------------------------- config_gen


def test_generate_run_config_valid(env):
    out_dir = env.tmp / "run1" / "output"
    result = config_gen.generate_run_config(
        env.settings,
        env.tmp / "run1",
        {
            "Global.epoch_num": 2,
            "Global.save_model_dir": str(out_dir),
            "Global.pretrained_model": "https://example.com/x.pdparams",
            "Global.distributed": False,
            "Train.dataset.data_dir": str(env.data),
            "Train.dataset.label_file_list": [str(env.data / "train_label.txt")],
            "Train.loader.batch_size_per_card": 2,
            "Train.loader.num_workers": 0,
            "Eval.dataset.data_dir": str(env.data),
            "Eval.dataset.label_file_list": [str(env.data / "eval_label.txt")],
        },
    )
    cfg = yaml.safe_load(Path(result["run_config"]).read_text(encoding="utf-8"))
    assert cfg["Global"]["epoch_num"] == 2
    assert cfg["Global"]["distributed"] is False
    assert cfg["Train"]["loader"]["batch_size_per_card"] == 2
    assert cfg["Train"]["dataset"]["data_dir"] == str(env.data)
    assert result["n_overrides"] == 10
    # total_epoch kept consistent with the overridden epoch_num
    transforms = cfg["Train"]["dataset"]["transforms"]
    assert transforms[0]["MakeBorderMap"]["total_epoch"] == 2
    # base config preserved + audit trail written
    assert Path(result["base_config_copy"]).is_file()
    base_after = yaml.safe_load(Path(result["base_config_copy"]).read_text(encoding="utf-8"))
    assert base_after["Global"]["epoch_num"] == 500
    audit = json.loads(Path(result["overrides_file"]).read_text(encoding="utf-8"))
    assert audit["Global.epoch_num"] == {"old": 500, "new": 2}
    assert audit["Global.pretrained_model"]["new"] == "https://example.com/x.pdparams"


def test_base_config_file_never_modified(env):
    base = env.repo / "configs" / "det" / "PP-OCRv5" / "PP-OCRv5_server_det.yml"
    before = base.read_bytes()
    config_gen.generate_run_config(env.settings, env.tmp / "r0", {"Global.epoch_num": 1})
    assert base.read_bytes() == before


def test_generate_run_config_rejects_unknown_key(env):
    with pytest.raises(config_gen.ConfigGenError, match="not allowed"):
        config_gen.generate_run_config(
            env.settings, env.tmp / "rx", {"Architecture.Backbone.name": "Other"}
        )
    with pytest.raises(config_gen.ConfigGenError):
        config_gen.generate_run_config(
            env.settings, env.tmp / "rx", {"Loss.name": "OtherLoss"}
        )
    with pytest.raises(config_gen.ConfigGenError):
        config_gen.generate_run_config(
            env.settings, env.tmp / "rx", {"Optimizer.lr.learning_rate": 0.5}
        )


def test_generate_run_config_rejects_bad_values(env):
    cases = [
        {"Train.loader.batch_size_per_card": 0},
        {"Train.loader.batch_size_per_card": True},
        {"Train.loader.num_workers": 99},
        {"Global.epoch_num": -1},
        {"Global.eval_batch_step": [0]},
        {"Global.eval_batch_step": [0, 0]},
        {"Global.distributed": "yes"},
        {"Global.pretrained_model": str(env.tmp / "nope.pdparams")},
        {"Train.dataset.label_file_list": [str(env.tmp / "nope.txt")]},
        {"Train.dataset.label_file_list": []},
        {"Train.dataset.data_dir": str(env.tmp / "nodir")},
    ]
    for overrides in cases:
        with pytest.raises(config_gen.ConfigGenError):
            config_gen.generate_run_config(env.settings, env.tmp / "ry", overrides)


def test_generate_run_config_local_pretrained_must_exist(env):
    local = env.tmp / "base.pdparams"
    local.write_bytes(b"x")
    result = config_gen.generate_run_config(
        env.settings,
        env.tmp / "rz",
        {"Global.pretrained_model": str(local)},
    )
    cfg = yaml.safe_load(Path(result["run_config"]).read_text(encoding="utf-8"))
    assert cfg["Global"]["pretrained_model"] == str(local)


def test_generate_run_config_checkpoint_prefix_validation(env):
    """Phase 06F item 3: ``Global.checkpoints`` must be a bare prefix whose
    ``.pdparams`` exists; suffixed or missing values are rejected because the
    official load_model appends .pdparams/.pdopt/.states itself."""
    out = env.tmp / "ckpt_out"
    out.mkdir()
    prefix = out / "best_accuracy"
    Path(str(prefix) + ".pdparams").write_bytes(b"x")
    result = config_gen.generate_run_config(
        env.settings, env.tmp / "rc", {"Global.checkpoints": str(prefix)})
    cfg = yaml.safe_load(Path(result["run_config"]).read_text(encoding="utf-8"))
    assert cfg["Global"]["checkpoints"] == str(prefix)
    with pytest.raises(config_gen.ConfigGenError):
        config_gen.generate_run_config(
            env.settings, env.tmp / "rc2",
            {"Global.checkpoints": str(prefix) + ".pdparams"})
    with pytest.raises(config_gen.ConfigGenError):
        config_gen.generate_run_config(
            env.settings, env.tmp / "rc3",
            {"Global.checkpoints": str(out / "missing")})


# -------------------------------------------------------------- base_models


def _ref(**over):
    ref = {
        "name": "X",
        "kind": "official_training_checkpoint",
        "filename": "m.pdparams",
        "url": "https://example.com/m.pdparams",
        "source_doc": "doc",
        "expected_size_bytes": None,
        "expected_sha256": None,
    }
    ref.update(over)
    return ref


def _write_model(settings: Settings, name: str, data: bytes) -> Path:
    d = settings.base_models_dir
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_bytes(data)
    return p


def test_base_model_verify_ok(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    payload = b"hello weights"
    _write_model(settings, "m.pdparams", payload)
    ref = _ref(
        expected_size_bytes=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    res = base_models.verify_base_model(settings, ref)
    assert res["status"] == "ok"
    assert res["sha256"] == ref["expected_sha256"]


def test_base_model_verify_missing(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    assert base_models.verify_base_model(settings, _ref())["status"] == "missing"


def test_base_model_verify_size_mismatch(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    _write_model(settings, "m.pdparams", b"12345")
    res = base_models.verify_base_model(settings, _ref(expected_size_bytes=6))
    assert res["status"] == "size_mismatch"


def test_base_model_verify_sha_mismatch(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    _write_model(settings, "m.pdparams", b"12345")
    res = base_models.verify_base_model(
        settings, _ref(expected_size_bytes=5, expected_sha256="0" * 64)
    )
    assert res["status"] == "sha256_mismatch"


def test_base_model_registry_shape():
    assert len(base_models.BASE_MODELS) >= 1
    for ref in base_models.BASE_MODELS:
        for key in ("name", "kind", "filename", "url", "source_doc", "expected_sha256"):
            assert key in ref and ref[key]
        assert len(ref["expected_sha256"]) == 64
    official = [r for r in base_models.BASE_MODELS if r["name"] == "PP-OCRv5_server_det"]
    assert official, "official PP-OCRv5_server_det base model must be registered"
    assert official[0]["expected_size_bytes"] == 105414496


# --------------------------------------------------------------------- runs


def test_create_run_dir(env):
    p = runs.create_run_dir(env.settings, "run_20261230_120000")
    assert (p / "output").is_dir()
    with pytest.raises(runs.RunIdError):
        runs.create_run_dir(env.settings, "run_20261230_120000")


def test_sanitize_run_id():
    for bad in ["", "../x", "a/b", "a\\b", ".", "..", "run id", "-lead", "x" * 200, "run."]:
        with pytest.raises(runs.RunIdError):
            runs.sanitize_run_id(bad)
    assert runs.sanitize_run_id("run_01.v2-x") == "run_01.v2-x"


def test_list_runs_excludes_base_models(env):
    runs.create_run_dir(env.settings, "run_a")
    env.settings.base_models_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["run_id"] for r in runs.list_runs(env.settings)]
    assert "run_a" in ids
    assert env.settings.training.base_models_dirname not in ids


# -------------------------------------------------------------- environment


def test_probe_python_structural():
    res = environment.probe_python(sys.executable, ["numpy", "definitely-not-a-package"], 120)
    assert "error" not in res
    assert res["packages"]["numpy"] is not None
    assert res["packages"]["definitely-not-a-package"] is None


def test_probe_python_bad_interpreter():
    bogus = Path(sys.executable).parent / "no_such_python_xyz.exe"
    res = environment.probe_python(str(bogus), [], 60)
    assert "error" in res


def test_collect_environment_keys(env):
    rep = environment.collect_environment(env.settings)
    for key in (
        "collected_utc",
        "backend_python",
        "platform",
        "training_python",
        "gpu",
        "repo",
        "disk",
        "warnings",
    ):
        assert key in rep
    assert rep["repo"]["exists"] is True
    assert rep["repo"]["base_config_exists"] is True
    assert rep["disk"]["free_bytes"] > 0
    assert isinstance(rep["warnings"], list)