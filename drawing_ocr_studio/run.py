"""Launch the Drawing OCR Training Studio server (API + built frontend)."""
from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backend.config import load_settings  # noqa: E402


def main() -> None:
    settings = load_settings()
    print(f"Drawing OCR Training Studio - http://{settings.host}:{settings.port}")
    print(f"Workspace: {settings.workspace}")
    uvicorn.run("backend.main:app", host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()