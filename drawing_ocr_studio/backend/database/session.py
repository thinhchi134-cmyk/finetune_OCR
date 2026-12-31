"""Database engine, session management and schema migration.

Phase 03 adds columns to ``annotations``/``images`` and a new ``ocr_jobs``
table. The migration is strictly additive (backward compatible): existing
columns are never altered or dropped, and the database file is backed up
before any ALTER runs. A ``meta`` table tracks the schema version so the
migration executes exactly once.
"""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

SCHEMA_VERSION = 6  # 1 = Phase 01-02, 2 = Phase 03 (OCR review fields),
# 3 = Phase 04 (datasets / dataset_jobs / dataset_versions tables; additive,
# created by create_all — no column changes),
# 4 = Phase 05 (training_runs / training_events tables; additive, created by
# create_all — no column changes; existing DB is backed up before migration),
# 5 = Phase 06 (evaluation_runs / evaluation_events tables; additive, created
# by create_all — no column changes; existing DB is backed up before
# migration),
# 6 = Phase 06 B2 (training_runs.task det|rec column; additive ALTER, existing
# rows default to 'det' — every run so far is a det run).

# Additive columns: (table, column, DDL type + default)
_ADDED_COLUMNS = {
    "annotations": [
        ("suggested_transcription", "TEXT DEFAULT ''"),
        ("geometry_status", "TEXT DEFAULT 'proposed'"),
        ("transcription_status", "TEXT DEFAULT 'missing'"),
        ("text_presence", "TEXT DEFAULT 'unknown'"),
        ("provenance", "TEXT DEFAULT '{}'"),
    ],
    "images": [
        ("geometry_complete", "BOOLEAN DEFAULT 0"),
        ("transcription_complete", "BOOLEAN DEFAULT 0"),
    ],
    "training_runs": [
        ("task", "VARCHAR(16) DEFAULT 'det'"),
    ],
}

_BACKFILL_SQL = """
UPDATE annotations SET
    geometry_status = status,
    transcription_status = CASE
        WHEN status = 'reviewed' AND TRIM(COALESCE(transcription, '')) <> ''
        THEN 'reviewed' ELSE 'missing' END,
    text_presence = CASE
        WHEN TRIM(COALESCE(transcription, '')) <> '' THEN 'text'
        ELSE 'unknown' END
"""


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
        )
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def init_db(self) -> None:
        self._migrate()
        Base.metadata.create_all(self.engine)

    # ------------------------------------------------------------ migration

    def _read_version(self, conn) -> int:
        tables = set(inspect(conn).get_table_names())
        if "meta" not in tables:
            # Pre-versioned database: infer from the legacy schema.
            return 1 if "annotations" in tables else 0
        row = conn.execute(
            text("SELECT value FROM meta WHERE key = 'schema_version'")
        ).fetchone()
        return int(row[0]) if row and str(row[0]).isdigit() else 0

    def _write_version(self, conn, version: int) -> None:
        conn.execute(text("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"))
        conn.execute(
            text(
                "INSERT INTO meta (key, value) VALUES ('schema_version', :v) "
                "ON CONFLICT(key) DO UPDATE SET value = :v"
            ),
            {"v": str(version)},
        )

    def _migrate(self) -> None:
        fresh = not self.db_path.exists()
        with self.engine.begin() as conn:
            if fresh:
                # New database: create_all() builds the current schema; just
                # stamp the version (no backup/ALTER needed).
                self._write_version(conn, SCHEMA_VERSION)
                return
            version = self._read_version(conn)
            if version >= SCHEMA_VERSION:
                return
            tables = set(inspect(conn).get_table_names())
            # Back up BEFORE touching the schema (spec: backup first).
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            backup = self.db_path.with_name(f"studio.db.bak-v{version}-{stamp}")
            shutil.copy2(self.db_path, backup)
            for table, columns in _ADDED_COLUMNS.items():
                if table not in tables:
                    continue
                existing = {
                    row[1]
                    for row in conn.execute(text(f"PRAGMA table_info({table})"))
                }
                for name, ddl in columns:
                    if name not in existing:
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
            if "annotations" in tables:
                conn.execute(text(_BACKFILL_SQL))
            self._write_version(conn, SCHEMA_VERSION)

    # ------------------------------------------------------------- sessions

    def session(self) -> Session:
        return self.session_factory()