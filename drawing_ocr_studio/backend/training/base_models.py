"""Phase 05A — base model reference & integrity verification.

The fine-tuning base checkpoint is the OFFICIAL full training checkpoint for
PP-OCRv5_server_det, published in the pinned repo's model list. Verification
re-checks size and SHA256 against the recorded provenance before any run may
use the file; a mismatch or missing file blocks training (05C enforces this).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from .environment import sha256_file

#: Official base models (Phase 05 det, Phase 06 B2 rec). ``task`` selects the
#: fine-tuning target; ``base_model_index`` in create_run indexes the refs of
#: the requested task (see ``refs_for_task``).
BASE_MODELS: list[dict] = [
    {
        "name": "PP-OCRv5_server_det",
        "task": "det",
        "kind": "official_training_checkpoint",
        "filename": "PP-OCRv5_server_det_pretrained.pdparams",
        "url": (
            "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
            "PP-OCRv5_server_det_pretrained.pdparams"
        ),
        "source_doc": (
            "PaddlePaddle/PaddleOCR docs/version3.x/model_list.md line 58 "
            "(tag v3.8.0, commit 5cf92330404ea5860077b488557bdce2268e980e)"
        ),
        "expected_size_bytes": 105414496,
        "expected_sha256": "2802f7d4748ea592819ae4550c195c5bdb43755dfdb5ebd25e01bb4d885aebc9",
        "downloaded_utc": "2026-12-30",
        "note": "Downloaded under user approval; full training weights (553/553 keys).",
    },
    {
        "name": "PP-OCRv5_server_rec",
        "task": "rec",
        "kind": "official_training_checkpoint",
        "filename": "PP-OCRv5_server_rec_pretrained.pdparams",
        "url": (
            "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
            "PP-OCRv5_server_rec_pretrained.pdparams"
        ),
        "source_doc": (
            "PaddlePaddle/PaddleOCR docs/version3.x/model_list.md line 189 "
            "(tag v3.8.0, commit 5cf92330404ea5860077b488557bdce2268e980e)"
        ),
        "expected_size_bytes": 214594738,
        "expected_sha256": "8ce5dfc1294af6ee680d562841a9909257d6a9a9242387c2e8dc50ea8f647143",
        "downloaded_utc": "2026-12-31",
        "note": (
            "Full training checkpoint (545 keys, dynamic names backbone.*/head.*). "
            "Loads backbone + head.ctc_encoder (svtr neck) + head.before_gtc + "
            "head.gtc_head decoder; head.ctc_head.fc (18385 classes) and the NRTR "
            "vocab embeddings re-initialise for the VN-extended 18398-entry "
            "dictionary — expected (todo B2)."
        ),
    },
]


def refs_for_task(task: str) -> list[dict]:
    """Base-model refs usable for one fine-tuning task (det | rec)."""
    return [r for r in BASE_MODELS if r.get("task", "det") == task]


def base_model_path(settings: Settings, ref: dict) -> Path:
    return settings.base_models_dir / ref["filename"]


def verify_base_model(settings: Settings, ref: dict, compute_sha: bool = True) -> dict:
    """Verify one base model reference; returns an enriched copy.

    status: ``ok`` | ``missing`` | ``size_mismatch`` | ``sha256_mismatch``
    """
    out = dict(ref)
    path = base_model_path(settings, ref)
    out["path"] = str(path)
    out["verified_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not path.is_file():
        out["status"] = "missing"
        return out
    size = path.stat().st_size
    out["size_bytes"] = size
    if ref.get("expected_size_bytes") is not None and size != ref["expected_size_bytes"]:
        out["status"] = "size_mismatch"
        return out
    if compute_sha:
        actual = sha256_file(path)
        out["sha256"] = actual
        if (
            ref.get("expected_sha256") is not None
            and actual != ref["expected_sha256"]
        ):
            out["status"] = "sha256_mismatch"
            return out
    out["status"] = "ok"
    return out


def verify_all(settings: Settings, compute_sha: bool = True) -> list[dict]:
    return [verify_base_model(settings, ref, compute_sha=compute_sha) for ref in BASE_MODELS]