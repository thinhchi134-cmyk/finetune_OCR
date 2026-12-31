"""Evaluation contracts, capabilities and configuration validation (Phase 06A).

Single source of truth for what the evaluation UI/API may expose: only
parameters the selected inference implementation actually supports
(PaddleOCR v3.8.0 ``DetResizeForTest`` + ``DBPostProcess``).  Anything the
official stack cannot honour is listed under ``unsupported`` and must not be
rendered as a control.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


def model_dir_name(model_id: str) -> str:
    """Filesystem-safe directory name for a model id.

    Registry ids like ``ft:<run_id>`` / ``pretrained:<name>`` contain ``:``
    which Windows forbids in paths; artifact directories (worker outputs,
    prepared models) always use this sanitized form. Same rule as
    ``models_registry.prepared_inference_dir``.
    """
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)

# --- lifecycle states (spec §24) ------------------------------------------
EVAL_STATES = [
    "created",
    "preflight",
    "blocked",
    "queued",
    "initializing",
    "warming_up",
    "evaluating",
    "matching",
    "analyzing",
    "generating_artifacts",
    "verifying",
    "cancelling",
    "cancelled",
    "completed",
    "failed",
]
FINAL_STATES = {"completed", "failed", "cancelled"}
ACTIVE_STATES = set(EVAL_STATES) - FINAL_STATES - {"created", "blocked"}

MODES = ("A", "B")  # A = controlled, B = deployment configuration
PARTITIONS = ("val", "test")

# Spec §19 suggested resolution sweep candidates.  "native" = no resize
# (DetResizeForTest type1 image_shape) where supported.
RESOLUTION_CANDIDATES = [960, 1536, 1920, 2560, 3000, "native"]

# Spec §18 default text-size bins (diagnostic, not readability thresholds).
DEFAULT_TEXT_SIZE_BINS = [8, 16, 32, 64]

# Spec §17 manual false-positive review taxonomy (review labels only).
FP_REVIEW_TAXONOMY = [
    "circular_structural_symbol",
    "rectangular_structural_symbol",
    "pile_symbol",
    "grid_intersection",
    "dimension_line",
    "arrowhead",
    "hatch_pattern",
    "structural_wall_or_column",
    "table_border",
    "drawing_frame",
    "leader_line",
    "other_geometric_symbol",
    "unknown",
]

# What the selected inference implementation (official PaddleOCR v3.8.0)
# actually supports.  Capabilities are reported to the UI via
# GET /api/evaluation/capabilities; unsupported entries must never be
# rendered as controls (spec §5).
CAPABILITIES = {
    "supported": {
        "resolution": {
            "mechanism": "DetResizeForTest(limit_side_len, limit_type) / image_shape",
            "candidates": RESOLUTION_CANDIDATES,
            "resize_policies": ["min", "max", "resize_long"],
            "note": "sides rounded to multiples of 32; max_side_limit=4000",
        },
        "postprocess": {
            "mechanism": "DBPostProcess",
            "thresh": [0.0, 1.0],
            "box_thresh": [0.0, 1.0],
            "unclip_ratio": [0.5, 5.0],
            "box_type": ["quad", "poly"],
        },
        "performance": {"warmup": True, "repeats": True, "gpu_sync": True},
        "resolution_benchmark": {"partitions": ["val"], "one_config_at_a_time": True},
        "partition_policy": {"dev": "val", "held_out": "test (explicit authorization)"},
    },
    "unsupported": {
        "confidence_scores": "DBPostProcess.__call__ returns only polygons; no scores emitted",
        "map": "no mAP implementation in official det stack; scores unavailable",
        "limit_side_list": "does not exist in PaddleOCR v3.8.0",
        "poly_polygon_mode": "does not exist in PaddleOCR v3.8.0 (box_type: quad|poly only)",
        "multi_scale_recovery": "out of scope for Phase 06 (spec §19)",
        "automatic_gt_correction": "out of scope (spec §32)",
    },
}


@dataclass
class ModelSelection:
    """One selected detector model + (mode B) its own inference config."""
    model_id: str
    config: dict = field(default_factory=dict)  # mode B per-model overrides


@dataclass
class EvalConfig:
    run_name: str = ""
    dataset_id: str = ""
    dataset_version: str = ""
    partition: str = "val"
    mode: str = "A"
    models: list[ModelSelection] = field(default_factory=list)
    baseline_model_id: str = ""
    resolution: int | str = 1920
    resize_policy: str = "min"
    box_type: str = "quad"
    thresh: float = 0.3
    box_thresh: float = 0.6
    unclip_ratio: float = 1.5
    warmup: int = 2
    repeats: int = 1
    diag_thresholds: dict = field(default_factory=dict)
    text_size_bins: list = field(default_factory=lambda: list(DEFAULT_TEXT_SIZE_BINS))
    category_filters: list = field(default_factory=list)
    seed: int = 20261230
    resolution_benchmark: dict = field(default_factory=lambda: {"enabled": False, "candidates": []})
    performance_repeats: int = 1
    test_authorization: dict = field(default_factory=dict)  # required when partition == test

    def to_dict(self) -> dict:
        return {
            "run_name": self.run_name,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "partition": self.partition,
            "mode": self.mode,
            "models": [
                {"model_id": m.model_id, "config": m.config} for m in self.models
            ],
            "baseline_model_id": self.baseline_model_id,
            "resolution": self.resolution,
            "resize_policy": self.resize_policy,
            "box_type": self.box_type,
            "thresh": self.thresh,
            "box_thresh": self.box_thresh,
            "unclip_ratio": self.unclip_ratio,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "diag_thresholds": self.diag_thresholds,
            "text_size_bins": self.text_size_bins,
            "category_filters": self.category_filters,
            "seed": self.seed,
            "resolution_benchmark": self.resolution_benchmark,
            "performance_repeats": self.performance_repeats,
            "test_authorization": self.test_authorization,
        }


def config_errors(cfg: EvalConfig, known_model_ids: set[str] | None = None) -> list[str]:
    """Validation errors for a candidate configuration (empty = valid).

    Enforces spec §5/§9/§10/§19: only supported parameters, baseline present,
    mode B carries per-model configs, held-out test partition requires an
    explicit authorization record, resolution benchmark restricted to val.
    """
    errs: list[str] = []
    if not cfg.dataset_id or not cfg.dataset_version:
        errs.append("dataset_id and dataset_version are required (immutable version)")
    if cfg.partition not in PARTITIONS:
        errs.append(f"partition must be one of {PARTITIONS}")
    if cfg.mode not in MODES:
        errs.append(f"mode must be one of {MODES}")
    if not cfg.models:
        errs.append("at least one model must be selected")
    if len(cfg.models) < 1:
        errs.append("at least one model must be selected")
    ids = [m.model_id for m in cfg.models]
    if len(ids) != len(set(ids)):
        errs.append("duplicate model_id in selection")
    if known_model_ids is not None:
        for mid in ids:
            if mid not in known_model_ids:
                errs.append(f"unknown model_id: {mid}")
    if cfg.baseline_model_id not in ids:
        errs.append("baseline_model_id must be one of the selected models")
    if cfg.mode == "B":
        for m in cfg.models:
            if not m.config:
                errs.append(f"mode B requires an explicit inference config for model {m.model_id}")
    else:
        for m in cfg.models:
            if m.config:
                errs.append(f"mode A forbids per-model config overrides ({m.model_id})")
    if cfg.partition == "test":
        auth = cfg.test_authorization or {}
        if not auth.get("authorized"):
            errs.append("held-out test partition requires explicit authorization")
        if not str(auth.get("note", "")).strip():
            errs.append("held-out test authorization requires a recorded note")
    if cfg.resolution not in RESOLUTION_CANDIDATES:
        errs.append(f"resolution must be one of {RESOLUTION_CANDIDATES}")
    if cfg.resize_policy not in ("min", "max", "resize_long"):
        errs.append("resize_policy must be min|max|resize_long")
    if cfg.box_type not in ("quad", "poly"):
        errs.append("box_type must be quad|poly (official DBPostProcess v3.8.0)")
    if not (0.0 <= cfg.thresh <= 1.0):
        errs.append("thresh out of range [0,1]")
    if not (0.0 <= cfg.box_thresh <= 1.0):
        errs.append("box_thresh out of range [0,1]")
    if not (0.5 <= cfg.unclip_ratio <= 5.0):
        errs.append("unclip_ratio out of supported range [0.5,5.0]")
    if cfg.warmup < 0:
        errs.append("warmup must be >= 0")
    if cfg.repeats < 1:
        errs.append("repeats must be >= 1")
    if cfg.performance_repeats < 1:
        errs.append("performance_repeats must be >= 1")
    bins = list(cfg.text_size_bins)
    if bins != sorted(bins) or any(b <= 0 for b in bins):
        errs.append("text_size_bins must be positive and ascending")
    rb = cfg.resolution_benchmark or {}
    if rb.get("enabled"):
        if cfg.partition != "val":
            errs.append("resolution benchmark is validation-only (spec §19)")
        cands = rb.get("candidates") or []
        if not cands:
            errs.append("resolution benchmark requires candidate resolutions")
        for c in cands:
            if c not in RESOLUTION_CANDIDATES:
                errs.append(f"unsupported resolution candidate: {c}")
    return errs


def capabilities_report() -> dict:
    return dict(CAPABILITIES)