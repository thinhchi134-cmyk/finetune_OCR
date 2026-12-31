"""Phase 05A — run-specific training config generator.

Loads the pinned official base config (``PP-OCRv5_server_det.yml``), applies
WHITELISTED and validated overrides, and writes a run-specific config next to
a preserved copy of the base config plus an ``overrides.json`` audit trail.
The base config file itself is never modified.

The official architecture, loss, optimizer and transforms are NOT overridable
here (spec: use the official training implementation; only data paths,
schedule and resource knobs may change).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from ..config import Settings


class ConfigGenError(ValueError):
    """Raised for unknown override keys or invalid override values."""


def _pos_int(value, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigGenError(f"{key}: expected int >= 1, got {value!r}")
    return value


def _bounded_int(lo: int, hi: int, key: str):
    def check(value, _key: str | None = None) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
            raise ConfigGenError(f"{key}: expected int in [{lo}, {hi}], got {value!r}")
        return value

    return check


def _bool(value, key: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigGenError(f"{key}: expected bool, got {value!r}")
    return value


def _batch_step(value, key: str) -> list:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in value)
        or value[1] < 1
    ):
        raise ConfigGenError(f"{key}: expected [start, step] with step >= 1, got {value!r}")
    return [int(value[0]), int(value[1])]


def _path_str(value, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigGenError(f"{key}: expected non-empty path string, got {value!r}")
    return value


def _existing_path_str(value, key: str) -> str:
    value = _path_str(value, key)
    if not Path(value).exists():
        raise ConfigGenError(f"{key}: path does not exist: {value}")
    return value


def _url_or_existing_path(value, key: str) -> str:
    value = _path_str(value, key)
    if value.startswith(("http://", "https://")):
        return value
    if not Path(value).exists():
        raise ConfigGenError(f"{key}: local file does not exist: {value}")
    return value


def _checkpoint_prefix(value, key: str) -> str:
    """Official full-resume prefix (Phase 06F item 3).

    ``load_model`` (PaddleOCR ppocr/utils/save_load.py) appends
    ``.pdparams``/``.pdopt``/``.states`` to ``Global.checkpoints`` itself, so
    the value must be the bare prefix and the weights file must exist.
    """
    value = _path_str(value, key)
    if value.endswith((".pdparams", ".pdopt", ".states")):
        raise ConfigGenError(
            f"{key}: official load_model appends .pdparams/.pdopt/.states to "
            f"the prefix; got {value!r}"
        )
    if not Path(value + ".pdparams").is_file():
        raise ConfigGenError(
            f"{key}: checkpoint prefix has no .pdparams file: {value}")
    return value


def _existing_path_list(value, key: str) -> list:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigGenError(f"{key}: expected non-empty list of paths, got {value!r}")
    out = []
    for item in value:
        item = _existing_path_str(item, key)
        out.append(item)
    return out


#: Whitelisted, validated override keys (dotted config paths).
ALLOWED_OVERRIDES: dict[str, object] = {
    "Global.epoch_num": _pos_int,
    "Global.save_epoch_step": _pos_int,
    "Global.eval_batch_step": _batch_step,
    "Global.print_batch_step": _pos_int,
    "Global.save_model_dir": _path_str,
    "Global.save_res_path": _path_str,
    "Global.pretrained_model": _url_or_existing_path,
    "Global.checkpoints": _checkpoint_prefix,
    "Global.distributed": _bool,
    "Global.debug": _bool,
    "Global.use_gpu": _bool,
    "Train.dataset.data_dir": _existing_path_str,
    "Train.dataset.label_file_list": _existing_path_list,
    "Train.loader.batch_size_per_card": _bounded_int(1, 64, "Train.loader.batch_size_per_card"),
    "Train.loader.num_workers": _bounded_int(0, 64, "Train.loader.num_workers"),
    "Train.loader.shuffle": _bool,
    "Train.loader.drop_last": _bool,
    "Eval.dataset.data_dir": _existing_path_str,
    "Eval.dataset.label_file_list": _existing_path_list,
    # --- rec-only knobs (Phase 06 B2). Rejected on det runs: the det base
    # config has no Train.sampler node and character_dict_path/max_text_length
    # are meaningless for detection.
    "Global.character_dict_path": _existing_path_str,
    "Global.max_text_length": _bounded_int(8, 512, "Global.max_text_length"),
    "Train.sampler.first_bs": _bounded_int(1, 128, "Train.sampler.first_bs"),
}

#: Override keys only valid on ``task="rec"`` runs (see ALLOWED_OVERRIDES).
REC_ONLY_OVERRIDES = {
    "Global.character_dict_path",
    "Global.max_text_length",
    "Train.sampler.first_bs",
}


def load_base_config(settings: Settings, task: str = "det") -> dict:
    if task not in ("det", "rec"):
        raise ConfigGenError(f"unknown fine-tuning task: {task!r}")
    path = settings.base_config_path_for(task)
    if not path.is_file():
        raise ConfigGenError(f"base config not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "Global" not in cfg or "Architecture" not in cfg:
        raise ConfigGenError(f"base config malformed: {path}")
    if cfg["Architecture"].get("model_type") != task:
        raise ConfigGenError(
            f"base config is not a {task} config "
            f"(model_type={cfg['Architecture'].get('model_type')!r})"
        )
    return cfg


def _set_dotted(cfg: dict, key: str, value) -> object:
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node[part]
    old = node.get(parts[-1])
    node[parts[-1]] = value
    return old


def _sync_total_epoch(cfg: dict, epochs: int) -> None:
    """Keep MakeBorderMap/MakeShrinkMap ``total_epoch`` consistent with the
    overridden epoch count (the YAML anchor is resolved at load time)."""

    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "total_epoch":
                    node[k] = epochs
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(cfg)


def generate_run_config(
    settings: Settings, run_dir: Path, overrides: dict, task: str = "det"
) -> dict:
    """Generate ``config_run.yml`` (+ preserved base copy + overrides audit).

    Raises ConfigGenError for unknown keys, invalid values, or rec-only keys
    on a det run. Returns a dict with the written paths and the recorded
    old->new override audit.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    unknown = [k for k in overrides if k not in ALLOWED_OVERRIDES]
    if unknown:
        raise ConfigGenError(
            "override keys not allowed (architecture/loss/optimizer/transforms "
            f"are official and fixed): {sorted(unknown)}"
        )
    if task != "rec":
        rec_only = [k for k in overrides if k in REC_ONLY_OVERRIDES]
        if rec_only:
            raise ConfigGenError(
                f"override keys not applicable to {task} runs: {sorted(rec_only)}"
            )

    cfg = load_base_config(settings, task)
    audit: dict[str, dict] = {}
    for key, raw in overrides.items():
        validator = ALLOWED_OVERRIDES[key]
        value = validator(raw, key)
        old = _set_dotted(cfg, key, value)
        audit[key] = {"old": old, "new": value}

    if "Global.epoch_num" in overrides:
        _sync_total_epoch(cfg, int(cfg["Global"]["epoch_num"]))

    run_cfg_path = run_dir / "config_run.yml"
    run_cfg_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    base_copy = run_dir / "config_base.yml"
    base_path = settings.base_config_path_for(task)
    shutil.copy2(base_path, base_copy)
    (run_dir / "overrides.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return {
        "run_config": str(run_cfg_path),
        "base_config": str(base_path),
        "base_config_copy": str(base_copy),
        "task": task,
        "overrides_file": str(run_dir / "overrides.json"),
        "n_overrides": len(audit),
        "overrides": audit,
    }