"""Shared API dependencies."""
from __future__ import annotations

from fastapi import Request


def get_db(request: Request):
    database = request.app.state.database
    session = database.session()
    try:
        yield session
    finally:
        session.close()


def get_settings(request: Request):
    return request.app.state.settings


def get_ocr_manager(request: Request):
    return request.app.state.ocr_manager


def get_dataset_manager(request: Request):
    return request.app.state.dataset_manager


def get_training_manager(request: Request):
    return request.app.state.training_manager


def get_evaluation_manager(request: Request):
    return request.app.state.evaluation_manager