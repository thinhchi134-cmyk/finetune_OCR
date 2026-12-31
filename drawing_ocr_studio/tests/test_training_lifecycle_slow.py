"""Phase 06 §28.2 — Stop/resume verification with REAL GPU smoke training.

Isolated synthetic lifecycle (spec PHASE_06.md §28 "Stop and resume
verification"):

1. create a smoke run (synthetic dataset, TEST-ONLY, 3 epochs, save every
   epoch) in an isolated temp workspace;
2. start it and wait until the first checkpoint file is written and stable;
3. ``stop_run`` mid-training → status ``cancelled``, checkpoint on disk is
   intact and recorded (safe interruption + valid checkpoint availability);
4. ``resume_run`` → follow-up run whose generated config uses the OFFICIAL
   full-resume mechanism: ``Global.checkpoints`` points at the old run's
   checkpoint prefix (no ``.pdparams`` suffix). Because the official save
   side writes ``<prefix>.pdopt`` (optimizer) and ``<prefix>.states`` (epoch),
   ``load_model`` restores weights + optimizer + epoch — a true full resume;
5. document both semantics (Phase 06F item 3): with ``.pdopt``/``.states``
   siblings the official ``load_model`` (ppocr/utils/save_load.py) takes the
   ``Global.checkpoints`` branch (full resume); without them the only
   supported mechanism is ``Global.pretrained_model`` — weights-only
   initialization, labelled "Continue from weights" in the UI. The unit test
   ``test_resume_override_for_selects_official_mechanism`` covers the
   fallback branch without a GPU.

Run explicitly (deselected by default, requires GPU + global py312 + base
model in the default workspace)::

    backend/.venv/Scripts/python.exe -m pytest tests/test_training_lifecycle_slow.py -m slow -q

Must NOT trigger unauthorized real (production) fine-tuning: only ``kind=
"smoke"`` runs on synthetic data are created here.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
import yaml

from backend.config import load_settings
from backend.database.session import Database
from backend.training.orchestrator import FINAL_STATES, TrainingOrchestrator

pytestmark = pytest.mark.slow

BASE_MODEL_FILENAME = "PP-OCRv5_server_det_pretrained.pdparams"
EPOCH_OVERRIDES = {"Global.epoch_num": 3, "Global.save_epoch_step": 1}


def _wait(orch: TrainingOrchestrator, run_id: str, predicate, timeout: float,
          what: str):
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = orch.get_run(run_id)
        if run is not None and predicate(run):
            return run
        time.sleep(0.5)
    run = orch.get_run(run_id)
    raise AssertionError(
        f"{what}: run {run_id} condition not met in {timeout}s "
        f"(status={run.status if run else '?'})"
    )


def _wait_terminal(orch: TrainingOrchestrator, run_id: str, timeout: float):
    return _wait(orch, run_id,
                 lambda r: r.status in FINAL_STATES, timeout,
                 "terminal status")


def _stable_checkpoint(out_dir: Path, timeout: float) -> Path:
    """First *.pdparams file whose size stops changing for ~2 s."""
    deadline = time.time() + timeout
    seen: dict[str, tuple[int, float]] = {}
    while time.time() < deadline:
        if out_dir.is_dir():
            for p in sorted(out_dir.rglob("*.pdparams")):
                try:
                    size = p.stat().st_size
                    mtime = p.stat().st_mtime
                except OSError:
                    continue
                if size <= 0:
                    continue
                prev = seen.get(str(p))
                seen[str(p)] = (size, mtime)
                if prev and prev[0] == size and (time.time() - mtime) >= 2.0:
                    return p
        time.sleep(0.5)
    raise AssertionError(f"no stable checkpoint appeared in {timeout}s "
                         f"({out_dir})")


@pytest.fixture()
def real_orch(tmp_path):
    """Real orchestrator in an isolated workspace with the real base model.

    Uses ``load_settings()`` so ``training_python``/``training_repo`` resolve
    exactly like the Studio server (configs/app_config.json + env overrides);
    only the workspace is redirected to an isolated temp directory.
    """
    default_base = load_settings().base_models_dir / BASE_MODEL_FILENAME
    if not default_base.is_file():
        pytest.skip(f"base model not available: {default_base}")
    settings = load_settings()
    settings.workspace = tmp_path / "ws"
    settings.db_path = settings.workspace / "studio.db"
    settings.workspace.mkdir(parents=True, exist_ok=True)
    (settings.workspace / "projects").mkdir(parents=True, exist_ok=True)
    dst_dir = settings.base_models_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(default_base, dst_dir / BASE_MODEL_FILENAME)

    database = Database(settings.db_path)
    database.init_db()
    orch = TrainingOrchestrator(settings, database.session_factory)
    report = orch.environment_report()
    gpus = (report.get("gpu") or {}).get("gpus") or []
    pkgs = ((report.get("training_python") or {}).get("packages") or {})
    if not gpus:
        pytest.skip("no GPU available for slow lifecycle test")
    if not any("paddle" in k.lower() for k in pkgs):
        pytest.skip(f"training_python has no paddle: {settings.training_python}")
    orch.start()
    yield orch
    orch.shutdown()


def test_stop_midrun_and_resume_official_checkpoint(real_orch):
    orch = real_orch

    # 1. isolated synthetic smoke run, 3 epochs, checkpoint every epoch.
    run = orch.create_run(kind="smoke", overrides=dict(EPOCH_OVERRIDES))
    assert run.status == "created"
    assert run.test_only is True
    orch.start_run(run.run_id)

    # 2. wait until running and the first checkpoint is stable on disk.
    _wait(orch, run.run_id, lambda r: r.status == "running", 120, "running")
    out_dir = Path(run.run_dir) / "output"
    ckpt = _stable_checkpoint(out_dir, timeout=300)
    assert ckpt.stat().st_size > 0

    # 3. safe interruption mid-training.
    result = orch.stop_run(run.run_id)
    assert result["run_id"] == run.run_id
    stopped = _wait_terminal(orch, run.run_id, timeout=120)
    assert stopped.status == "cancelled", stopped.error
    assert stopped.cancel_requested is True
    assert ckpt.is_file() and ckpt.stat().st_size > 0  # intact on disk
    recorded = json.loads(stopped.checkpoints or "[]")
    assert any(Path(c["path"]) == ckpt for c in recorded), \
        f"checkpoint {ckpt} not recorded: {recorded}"

    # 4. resume: follow-up run must use the official full-resume mechanism
    #    (Global.checkpoints) because the stopped run saved .pdopt/.states.
    best = json.loads(stopped.best_checkpoint or "{}")
    expected_ckpt = best.get("path") or str(out_dir / "latest.pdparams")
    expected_prefix = expected_ckpt[: -len(".pdparams")]
    assert Path(expected_prefix + ".pdopt").is_file(), \
        "stopped run did not save optimizer state (.pdopt)"
    new_run = orch.resume_run(run.run_id)
    assert new_run.resumed_from == run.run_id
    assert new_run.test_only is True
    assert new_run.run_id != run.run_id
    assert json.loads(new_run.config_info or "{}").get("resume_kind") == "full"

    cfg_path = Path(new_run.run_dir) / "config_run.yml"
    _wait(orch, new_run.run_id,
          lambda r: r.status in ("running", "completed", "failed")
          and cfg_path.is_file(), 180, "resumed run launched")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    loaded = Path(str(cfg["Global"]["checkpoints"]))
    assert loaded == Path(expected_prefix), \
        f"resumed config must use Global.checkpoints: {loaded} != {expected_prefix}"
    # load_model gives Global.checkpoints priority (the pretrained_model
    # branch is `elif`), so a leftover backbone URL in the base config is
    # ignored on a full resume — the official semantics, not a conflict.
    assert loaded.suffix == "", "checkpoints must be a bare prefix"

    # 5. the resumed run completes through the official checkpoints branch.
    final = _wait_terminal(orch, new_run.run_id, timeout=900)
    assert final.status == "completed", final.error
    assert final.resumed_from == run.run_id
    resumed_out = Path(new_run.run_dir) / "output"
    assert any(resumed_out.rglob("*.pdparams")), "resumed run saved no checkpoints"
    log = (Path(new_run.run_dir) / "train.log").read_text(
        encoding="utf-8", errors="replace")
    assert "resume from" in log, "official load_model did not take checkpoints branch"
    assert "train from scratch" not in log

    summary = {
        "stopped_run": run.run_id,
        "stopped_status": stopped.status,
        "stopped_checkpoint": str(ckpt),
        "resumed_run": new_run.run_id,
        "resumed_status": final.status,
        "resumed_global_checkpoints": str(loaded),
        "resume_semantics": ("official full resume (Global.checkpoints): "
                             "weights + optimizer (.pdopt) + epoch (.states)"),
    }
    print("\n§28.2 lifecycle summary:\n" + json.dumps(summary, indent=2))