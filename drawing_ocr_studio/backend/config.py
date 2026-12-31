"""Application settings for Drawing OCR Training Studio (Phase 01-02)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]  # drawing_ocr_studio/


@dataclass
class OcrSettings:
    """Phase 03 — isolated OCR worker configuration.

    The Studio backend venv is isolated and has NO paddle/paddlex. Inference
    runs in a separate worker process started with ``worker_python`` (an
    explicitly configured interpreter that has paddlepaddle-gpu). The worker
    imports the production ``drawing_ocr`` adapters from ``pipeline_root``
    (parent directory of the package); the production pipeline is never
    modified.
    """

    worker_python: str = ""
    worker_script: str = str(APP_ROOT / "backend" / "ocr_worker.py")
    pipeline_root: str = ""
    det_model: str = "PP-OCRv5_server_det"
    rec_model: str = "PP-OCRv5_server_rec"
    model_root: str = "~/.paddlex/official_models"
    device: str = "gpu:0"
    allow_cpu_fallback: bool = False
    resolution_mode: str = "fixed"  # fixed | native
    limit_side_len: int = 1920
    det_thresh: float = 0.3
    det_box_thresh: float = 0.6
    det_unclip_ratio: float = 1.5
    det_max_side_limit: int = 4000
    crop_padding: int = 2
    dedup_iou: float = 0.5
    dedup_contain: float = 0.85
    tesseract_exe: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    tesseract_languages: str = "eng+vie"
    tesseract_psm: int = 7
    tesseract_oem: int = 1
    tesseract_timeout: float = 30.0
    worker_timeout_s: float = 900.0


@dataclass
class TrainingSettings:
    """Phase 05 — PP-OCRv5_server_det fine-tuning settings.

    Training NEVER runs inside the backend venv (no paddle there). It runs in
    ``training_python`` (the approved global interpreter with paddle GPU and
    the Phase-05 training dependencies), launched as an isolated subprocess
    from the pinned official PaddleOCR repo clone at ``training_repo``.
    """

    training_python: str = ""  # empty -> falls back to ocr.worker_python
    training_repo: str = ""  # empty -> APP_ROOT.parent / "PaddleOCR"
    base_config_rel: str = "configs/det/PP-OCRv5/PP-OCRv5_server_det.yml"
    base_models_dirname: str = "_base_models"
    runs_dirname: str = "training_runs"
    probe_timeout_s: float = 120.0
    git_timeout_s: float = 30.0


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8080
    workspace: Path = APP_ROOT / "workspace"
    db_path: Path = field(init=False)
    frontend_dist: Path = APP_ROOT / "frontend" / "dist"
    ocr: OcrSettings = field(default_factory=OcrSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def __post_init__(self) -> None:
        self.db_path = self.workspace / "studio.db"
        self.workspace.mkdir(parents=True, exist_ok=True)
        (self.workspace / "projects").mkdir(parents=True, exist_ok=True)

    @property
    def training_python(self) -> str:
        return self.training.training_python or self.ocr.worker_python

    @property
    def training_repo_path(self) -> Path:
        if self.training.training_repo:
            return Path(self.training.training_repo)
        return APP_ROOT.parent / "PaddleOCR"

    @property
    def base_config_path(self) -> Path:
        return self.training_repo_path / self.training.base_config_rel

    @property
    def rec_base_config_path(self) -> Path:
        """Derived rec base config (workspace/configs), NEVER inside the
        official repo — see the provenance header of the file itself.

        Derived from PaddleOCR v3.8.0 configs/rec/PP-OCRv5/
        PP-OCRv5_server_rec.yml with a single change: Global.max_text_length
        25 -> 64 so long labels are not silently dropped by
        NRTRLabelEncode/BaseRecLabelEncode (todo B2, 2026-12-31).
        """
        return self.workspace / "configs" / "PP-OCRv5_server_rec_finetune.yml"

    def base_config_path_for(self, task: str) -> Path:
        """Base config path for one fine-tuning task (``det`` or ``rec``)."""
        if task == "rec":
            return self.rec_base_config_path
        return self.base_config_path

    @property
    def training_runs_dir(self) -> Path:
        path = self.workspace / self.training.runs_dirname
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def dictionaries_dir(self) -> Path:
        """Materialized character dictionaries (workspace/dictionaries).

        Imported dictionaries are only accepted from this directory so the
        browser can never point validation/export at an arbitrary file.
        """
        path = self.workspace / "dictionaries"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def base_models_dir(self) -> Path:
        return self.training_runs_dir / self.training.base_models_dirname

    @property
    def evaluation_runs_dir(self) -> Path:
        """Phase 06 evaluation runs root (workspace/evaluation_runs)."""
        path = self.workspace / "evaluation_runs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def evaluation_models_dir(self) -> Path:
        """Prepared/derived inference models for evaluation (TEST-ONLY aware)."""
        path = self.evaluation_runs_dir / "_models"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ocr_run_dir(self, project_id: str, job_id: str) -> Path:
        path = self.projects_dir / str(project_id) / "ocr_runs" / str(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def projects_dir(self) -> Path:
        return self.workspace / "projects"

    def project_dir(self, project_id: str) -> Path:
        path = self.projects_dir / str(project_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def images_dir(self, project_id: str) -> Path:
        path = self.project_dir(project_id) / "images"
        path.mkdir(parents=True, exist_ok=True)
        return path


def load_settings() -> Settings:
    """Load settings from configs/app_config.json, then environment overrides."""
    settings = Settings()
    config_file = APP_ROOT / "configs" / "app_config.json"
    if config_file.exists():
        try:
            data = json.loads(config_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
        if "host" in data:
            settings.host = str(data["host"])
        if "port" in data:
            settings.port = int(data["port"])
        if "workspace" in data:
            settings.workspace = Path(data["workspace"])
            settings.db_path = settings.workspace / "studio.db"
            settings.workspace.mkdir(parents=True, exist_ok=True)
            (settings.workspace / "projects").mkdir(parents=True, exist_ok=True)
        if "ocr" in data and isinstance(data["ocr"], dict):
            ocr = data["ocr"]
            for key in (
                "worker_python", "worker_script", "pipeline_root", "det_model",
                "rec_model", "model_root", "device", "resolution_mode",
                "tesseract_exe", "tesseract_languages",
            ):
                if key in ocr:
                    setattr(settings.ocr, key, str(ocr[key]))
            for key in (
                "allow_cpu_fallback",
            ):
                if key in ocr:
                    setattr(settings.ocr, key, bool(ocr[key]))
            for key in (
                "limit_side_len", "det_max_side_limit", "crop_padding",
                "tesseract_psm", "tesseract_oem",
            ):
                if key in ocr:
                    setattr(settings.ocr, key, int(ocr[key]))
            for key in (
                "det_thresh", "det_box_thresh", "det_unclip_ratio",
                "dedup_iou", "dedup_contain", "tesseract_timeout",
                "worker_timeout_s",
            ):
                if key in ocr:
                    setattr(settings.ocr, key, float(ocr[key]))
        if "training" in data and isinstance(data["training"], dict):
            training = data["training"]
            for key in (
                "training_python", "training_repo", "base_config_rel",
            ):
                if key in training:
                    setattr(settings.training, key, str(training[key]))
    # Environment overrides (used by tests and ad-hoc runs).
    if os.environ.get("STUDIO_HOST"):
        settings.host = os.environ["STUDIO_HOST"]
    if os.environ.get("STUDIO_PORT"):
        settings.port = int(os.environ["STUDIO_PORT"])
    if os.environ.get("STUDIO_WORKSPACE"):
        settings.workspace = Path(os.environ["STUDIO_WORKSPACE"])
        settings.db_path = settings.workspace / "studio.db"
        settings.workspace.mkdir(parents=True, exist_ok=True)
        (settings.workspace / "projects").mkdir(parents=True, exist_ok=True)
    if os.environ.get("STUDIO_OCR_WORKER_PYTHON"):
        settings.ocr.worker_python = os.environ["STUDIO_OCR_WORKER_PYTHON"]
    if os.environ.get("STUDIO_OCR_WORKER_SCRIPT"):
        settings.ocr.worker_script = os.environ["STUDIO_OCR_WORKER_SCRIPT"]
    if os.environ.get("STUDIO_OCR_PIPELINE_ROOT"):
        settings.ocr.pipeline_root = os.environ["STUDIO_OCR_PIPELINE_ROOT"]
    if os.environ.get("STUDIO_TRAINING_PYTHON"):
        settings.training.training_python = os.environ["STUDIO_TRAINING_PYTHON"]
    if os.environ.get("STUDIO_TRAINING_REPO"):
        settings.training.training_repo = os.environ["STUDIO_TRAINING_REPO"]
    return settings