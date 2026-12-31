"""FastAPI application factory for Drawing OCR Training Studio."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .config import Settings, load_settings
from .database.session import Database
from .datasets.jobs import DatasetJobManager
from .evaluation.orchestrator import EvaluationOrchestrator
from .services.ocr_jobs import OcrJobManager
from .training.orchestrator import TrainingOrchestrator

APP_VERSION = "0.6.0"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    database = Database(settings.db_path)
    database.init_db()

    ocr_manager = OcrJobManager(settings, database.session_factory)
    dataset_manager = DatasetJobManager(settings, database.session_factory)
    training_manager = TrainingOrchestrator(settings, database.session_factory)
    evaluation_manager = EvaluationOrchestrator(settings,
                                                database.session_factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ocr_manager.start()
        dataset_manager.start()
        training_manager.start()
        evaluation_manager.start()
        try:
            yield
        finally:
            evaluation_manager.shutdown()
            training_manager.shutdown()
            dataset_manager.shutdown()
            ocr_manager.shutdown()

    app = FastAPI(
        title="Drawing OCR Training Studio",
        version=APP_VERSION,
        description=(
            "Local web app for annotating engineering raster drawings, "
            "building OCR training datasets, fine-tuning PP-OCRv5 "
            "detection models and evaluating them with the official "
            "PaddleOCR evaluator (Phase 01-06)."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.database = database
    app.state.ocr_manager = ocr_manager
    app.state.dataset_manager = dataset_manager
    app.state.training_manager = training_manager
    app.state.evaluation_manager = evaluation_manager

    from .api import (
        routes_annotations,
        routes_datasets,
        routes_evaluation,
        routes_images,
        routes_ocr,
        routes_projects,
        routes_training,
    )

    app.include_router(routes_projects.router)
    app.include_router(routes_images.router)
    app.include_router(routes_annotations.router)
    app.include_router(routes_ocr.router)
    app.include_router(routes_datasets.router)
    app.include_router(routes_training.router)
    app.include_router(routes_evaluation.router)

    # Allow the Vite dev server (localhost:5173) during development.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": APP_VERSION,
            "phase": "phase-06",
            "workspace": str(settings.workspace),
        }

    # Serve the built frontend (single-port localhost deployment) with an
    # SPA fallback so deep links like /projects/<id> work. Registered last so
    # it never shadows the /api routes above.
    dist = settings.frontend_dist
    if dist.exists() and (dist / "index.html").exists():

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            candidate = (dist / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and str(candidate).startswith(str(dist.resolve()))
            ):
                return FileResponse(str(candidate))
            return FileResponse(str(dist / "index.html"))

    else:

        @app.get("/", include_in_schema=False)
        def frontend_missing():
            return {
                "detail": (
                    "Frontend build not found. Run `npm run build` in frontend/ "
                    "or start the Vite dev server on port 5173."
                )
            }

    return app


app = create_app()