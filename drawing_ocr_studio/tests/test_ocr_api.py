"""Phase 03 backend tests: migration, OCR job flow (fake worker), review.

Real-inference tests live in test_ocr_real.py (marker: slow).
Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests -q
"""
from __future__ import annotations

import io
import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.database.session import SCHEMA_VERSION, Database
from backend.main import create_app

TESTS = Path(__file__).resolve().parent
FAKE_WORKER = str(TESTS / "fake_ocr_worker.py")
FINAL = ("completed", "cancelled", "failed")


def make_png(width: int = 64, height: int = 32, color=(255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path):
    settings = Settings(workspace=tmp_path / "workspace")
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def ocr_client(tmp_path, monkeypatch):
    """App wired to the FAKE worker (stdlib only, deterministic output)."""
    monkeypatch.setenv("FAKE_WORKER_SLEEP_S", "0")
    settings = Settings(workspace=tmp_path / "workspace")
    settings.ocr.worker_python = sys.executable
    settings.ocr.worker_script = FAKE_WORKER
    # Stub pipeline root: capabilities only checks the package layout; the
    # fake worker never imports it.
    pipeline = tmp_path / "pipeline"
    (pipeline / "drawing_ocr").mkdir(parents=True)
    (pipeline / "drawing_ocr" / "__init__.py").write_text("")
    settings.ocr.pipeline_root = str(pipeline)
    model_root = tmp_path / "models"
    (model_root / "PP-OCRv5_server_det").mkdir(parents=True)
    (model_root / "PP-OCRv5_server_rec").mkdir(parents=True)
    settings.ocr.model_root = str(model_root)
    tess = tmp_path / "tesseract.exe"
    tess.write_bytes(b"")
    settings.ocr.tesseract_exe = str(tess)
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def project_id(client) -> str:
    r = client.post("/api/projects", json={"name": "P", "description": ""})
    assert r.status_code == 201
    return r.json()["id"]


def upload(client, pid: str, name: str = "draw.png", data: bytes | None = None):
    if data is None:
        data = make_png()
    r = client.post(
        f"/api/projects/{pid}/images",
        files=[("files", (name, data, "image/png"))],
    )
    assert r.status_code == 201, r.text
    return r.json()[0]


def create_ann(client, image_id: str, polygon, **kw):
    r = client.post(
        f"/api/images/{image_id}/annotations",
        json={"polygon": polygon, **kw},
    )
    assert r.status_code == 201, r.text
    return r.json()


def wait_job(client, job_id: str, timeout: float = 30.0) -> dict:
    end = time.time() + timeout
    job: dict = {}
    while time.time() < end:
        r = client.get(f"/api/ocr/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in FINAL:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} not finished in {timeout}s: {job}")


# --------------------------------------------------------------- capabilities

def test_capabilities_unconfigured_worker(client):
    r = client.get("/api/ocr/capabilities")
    assert r.status_code == 200
    caps = r.json()
    assert caps["worker_python_exists"] is False
    assert caps["ready"] is False
    assert all(not v for v in caps["modes"].values())
    assert any("worker_python" in w for w in caps["warnings"])


def test_capabilities_fake_worker_ready(ocr_client):
    caps = ocr_client.get("/api/ocr/capabilities").json()
    assert caps["ready"] is True
    assert caps["modes"]["det_only"] is True
    assert caps["modes"]["det_paddle"] is True
    assert caps["modes"]["det_paddle_tesseract"] is True


def test_auto_annotate_rejects_unavailable_mode(client, project_id):
    img = upload(client, project_id)
    r = client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_only"}
    )
    assert r.status_code == 409


def test_auto_annotate_validation(ocr_client, project_id):
    img = upload(ocr_client, project_id)  # 64x32
    # invalid mode -> pydantic 422
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "magic"}
    )
    assert r.status_code == 422
    # ROI outside the image -> 400
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate",
        json={"mode": "det_only", "rois": [{"bbox": [0, 0, 100, 100]}]},
    )
    assert r.status_code == 400
    # valid ROI inside -> accepted (202)
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate",
        json={"mode": "det_only", "rois": [{"bbox": [0, 0, 60, 30]}]},
    )
    assert r.status_code == 202
    wait_job(ocr_client, r.json()["id"])


# ------------------------------------------------------------- job lifecycle

def test_auto_annotate_end_to_end(ocr_client, project_id):
    img = upload(ocr_client, project_id)
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_paddle"}
    )
    assert r.status_code == 202
    job = wait_job(ocr_client, r.json()["id"])
    assert job["status"] == "completed", job["error"]
    assert job["detections_count"] == 3
    assert job["proposed_count"] == 2  # det-0002 duplicates det-0000
    assert job["duplicates_skipped"] == 1
    assert job["reviewed_untouched"] == 0
    assert job["device"] == "fake-gpu"
    assert job["run_dir"]

    doc = ocr_client.get(f"/api/images/{img['id']}/annotations").json()
    assert doc["schema_version"] == "2.0"
    anns = doc["annotations"]
    assert len(anns) == 2
    sugg = {a["suggested_transcription"]: a for a in anns}
    assert set(sugg) == {"FAKE TEXT 1", "FAKE TEXT 2"}
    for a in anns:
        assert a["source"] == "ocr"
        assert a["status"] == "proposed"
        assert a["geometry_status"] == "proposed"
        assert a["transcription_status"] == "proposed"
        assert a["text_presence"] == "unknown"
        assert a["provenance"]["job_id"] == job["id"]
        assert a["provenance"]["detector"]
        assert a["ocr_hypotheses"]
        assert a["ocr_hypotheses"][0]["engine"] == "paddleocr"

    # Diagnostics artifacts on disk
    run = Path(job["run_dir"])
    assert (run / "job_config.json").is_file()
    assert (run / "detections.json").is_file()
    assert (run / "recognition_hypotheses.json").is_file()


def test_reviewed_annotations_never_touched(ocr_client, project_id):
    img = upload(ocr_client, project_id)
    human = create_ann(
        ocr_client, img["id"],
        [[12.0, 12.0], [108.0, 12.0], [108.0, 38.0], [12.0, 38.0]],
        transcription="HUMAN 3000", status="reviewed",
    )
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_only"}
    )
    job = wait_job(ocr_client, r.json()["id"])
    assert job["status"] == "completed", job["error"]
    # det-0000 and det-0002 overlap the human-reviewed annotation
    assert job["reviewed_untouched"] == 2
    assert job["proposed_count"] == 1  # det-0001 only
    # det_only -> no hypotheses, suggestion empty
    doc = ocr_client.get(f"/api/images/{img['id']}/annotations").json()
    by_code = {a["annotation_id"]: a for a in doc["annotations"]}
    h = by_code[human["annotation_id"]]
    assert h["transcription"] == "HUMAN 3000"
    assert h["geometry_status"] == "reviewed"
    assert h["status"] == "reviewed"
    ocr_anns = [a for a in doc["annotations"] if a["source"] == "ocr"]
    assert len(ocr_anns) == 1
    assert ocr_anns[0]["suggested_transcription"] == ""
    assert ocr_anns[0]["transcription_status"] == "missing"
    assert ocr_anns[0]["ocr_hypotheses"] == []


def test_cancel_running_job(ocr_client, project_id, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_SLEEP_S", "5")
    img = upload(ocr_client, project_id)
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_paddle"}
    )
    assert r.status_code == 202
    job_id = r.json()["id"]
    time.sleep(1.0)  # let the worker start and enter the job
    r2 = ocr_client.post(f"/api/ocr/jobs/{job_id}/cancel")
    assert r2.status_code == 200
    job = wait_job(ocr_client, job_id, timeout=25)
    assert job["status"] == "cancelled"
    # No annotations were created by a cancelled job
    doc = ocr_client.get(f"/api/images/{img['id']}/annotations").json()
    assert doc["annotations"] == []


def test_job_history_endpoint(ocr_client, project_id):
    img = upload(ocr_client, project_id)
    r = ocr_client.post(
        f"/api/images/{img['id']}/auto-annotate", json={"mode": "det_only"}
    )
    job_id = r.json()["id"]
    wait_job(ocr_client, job_id)
    r = ocr_client.get(f"/api/images/{img['id']}/ocr-jobs")
    assert r.status_code == 200
    assert len(r.json()) == 1
    assert r.json()[0]["id"] == job_id
    r = ocr_client.get(f"/api/ocr/jobs/{job_id}")
    assert r.status_code == 200
    r = ocr_client.get("/api/ocr/jobs/does-not-exist")
    assert r.status_code == 404


# ------------------------------------------------------------- recognize one

def test_recognize_one_appends_and_protects(ocr_client, project_id):
    img = upload(ocr_client, project_id)
    a = create_ann(
        ocr_client, img["id"], [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
        transcription="HUMAN", status="reviewed",
    )
    b = create_ann(
        ocr_client, img["id"], [[60.0, 0.0], [110.0, 0.0], [110.0, 20.0], [60.0, 20.0]],
        status="proposed",
    )
    r = ocr_client.post(
        f"/api/annotations/{a['annotation_id']}/recognize",
        json={"mode": "det_paddle"},
    )
    assert r.status_code == 200, r.text
    ra = r.json()
    assert len(ra["ocr_hypotheses"]) == 1
    assert ra["ocr_hypotheses"][0]["raw_text"] == "RERUN TEXT"
    # Human-reviewed transcription is never replaced by a re-run suggestion
    assert ra["suggested_transcription"] == ""
    assert ra["transcription_status"] == "reviewed"

    r = ocr_client.post(
        f"/api/annotations/{b['annotation_id']}/recognize",
        json={"mode": "det_paddle"},
    )
    rb = r.json()
    assert rb["suggested_transcription"] == "RERUN TEXT"
    assert rb["transcription_status"] == "proposed"
    assert len(rb["ocr_hypotheses"]) == 1


# ------------------------------------------------------------ review actions

def test_review_action_transitions(client, project_id):
    img = upload(client, project_id)
    a = create_ann(
        client, img["id"],
        [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]],
        status="proposed",
    )
    assert a["geometry_status"] == "proposed"
    assert a["transcription_status"] == "missing"

    # accept geometry with nothing to accept -> 400
    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "accept_transcription"},
    )
    assert r.status_code == 400

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "accept_geometry"},
    )
    assert r.status_code == 200
    assert r.json()["geometry_status"] == "reviewed"
    assert r.json()["status"] == "proposed"  # transcription still missing

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "set_transcription", "transcription": " 3000 "},
    )
    assert r.json()["transcription"] == "3000"
    assert r.json()["transcription_status"] == "reviewed"
    assert r.json()["status"] == "reviewed"  # both resolved -> legacy reviewed

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "set_presence", "text_presence": "text"},
    )
    assert r.json()["text_presence"] == "text"

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "mark_ambiguous"},
    )
    assert r.json()["text_presence"] == "ambiguous"

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "mark_unreadable"},
    )
    assert r.json()["transcription_status"] == "unreadable"
    assert r.json()["status"] == "proposed"  # not fully resolved anymore

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "reject_geometry"},
    )
    assert r.json()["geometry_status"] == "rejected"
    assert r.json()["status"] == "rejected"

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "ignore"},
    )
    assert r.json()["ignore"] is True
    assert r.json()["geometry_status"] == "ignored"
    assert r.json()["status"] == "ignored"

    r = client.post(
        f"/api/annotations/{a['annotation_id']}/review",
        json={"action": "restore"},
    )
    assert r.json()["ignore"] is False
    assert r.json()["geometry_status"] == "proposed"
    assert r.json()["status"] == "proposed"


def test_manual_create_sets_phase03_fields(client, project_id):
    img = upload(client, project_id)
    a = create_ann(
        client, img["id"], [[0.0, 0.0], [9.0, 0.0], [9.0, 9.0]],
        transcription="3000",  # default status=reviewed
    )
    assert a["geometry_status"] == "reviewed"
    assert a["transcription_status"] == "reviewed"
    assert a["text_presence"] == "text"
    b = create_ann(
        client, img["id"], [[0.0, 0.0], [9.0, 0.0], [9.0, 9.0]],
        status="proposed",
    )
    assert b["geometry_status"] == "proposed"
    assert b["transcription_status"] == "missing"
    assert b["text_presence"] == "unknown"


# ------------------------------------------------------- summary & completion

def test_review_summary_and_completion(client, project_id):
    img = upload(client, project_id)
    r = client.get(f"/api/images/{img['id']}/review-summary").json()
    assert r["review_state"] == "not_started"
    assert r["total_annotations"] == 0

    a1 = create_ann(
        client, img["id"], [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]],
        status="proposed",
    )
    a2 = create_ann(
        client, img["id"], [[30.0, 0.0], [50.0, 0.0], [50.0, 10.0], [30.0, 10.0]],
        status="proposed",
    )
    r = client.get(f"/api/images/{img['id']}/review-summary").json()
    assert r["review_state"] == "in_progress"
    assert r["geometry"]["proposed"] == 2

    # no explicit confirmation -> 400
    r = client.post(f"/api/images/{img['id']}/complete-review", json={})
    assert r.status_code == 400
    # unresolved geometry -> 409 with the blocking codes
    r = client.post(
        f"/api/images/{img['id']}/complete-review",
        json={"confirm_geometry": True},
    )
    assert r.status_code == 409
    codes = set(r.json()["detail"]["unresolved_geometry"])
    assert codes == {a1["annotation_id"], a2["annotation_id"]}

    # resolve: a1 geometry reviewed, a2 ignored
    client.post(
        f"/api/annotations/{a1['annotation_id']}/review",
        json={"action": "accept_geometry"},
    )
    client.post(
        f"/api/annotations/{a2['annotation_id']}/review",
        json={"action": "ignore"},
    )
    r = client.post(
        f"/api/images/{img['id']}/complete-review",
        json={"confirm_geometry": True},
    )
    assert r.status_code == 200
    assert r.json()["geometry_complete"] is True
    assert r.json()["review_state"] == "geometry_complete"

    # transcription blocked while a1 has no transcription
    r = client.post(
        f"/api/images/{img['id']}/complete-review",
        json={"confirm_transcription": True},
    )
    assert r.status_code == 409
    assert a1["annotation_id"] in r.json()["detail"]["unresolved_transcription"]

    client.post(
        f"/api/annotations/{a1['annotation_id']}/review",
        json={"action": "set_transcription", "transcription": "3000"},
    )
    r = client.post(
        f"/api/images/{img['id']}/complete-review",
        json={"confirm_transcription": True},
    )
    assert r.status_code == 200
    assert r.json()["transcription_complete"] is True
    assert r.json()["review_state"] == "transcription_complete"
    # ImageOut reflects completion
    r = client.get(f"/api/images/{img['id']}")
    assert r.json()["review_state"] == "transcription_complete"
    assert r.json()["geometry_complete"] is True


def test_complete_transcription_requires_geometry(client, project_id):
    img = upload(client, project_id)
    create_ann(
        client, img["id"], [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]],
        transcription="3000",  # reviewed -> geometry+transcription resolved
    )
    r = client.post(
        f"/api/images/{img['id']}/complete-review",
        json={"confirm_transcription": True},
    )
    assert r.status_code == 409  # geometry not confirmed yet


# ----------------------------------------------------------------- migration

def test_migration_v1_to_v2(tmp_path):
    db_path = tmp_path / "studio.db"
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE projects (
            id VARCHAR(32) PRIMARY KEY, name VARCHAR(255) NOT NULL,
            description TEXT DEFAULT '', archived BOOLEAN DEFAULT 0,
            created_at DATETIME, updated_at DATETIME);
        CREATE TABLE images (
            id VARCHAR(32) PRIMARY KEY, project_id VARCHAR(32),
            filename VARCHAR(512), stored_path VARCHAR(1024),
            sha256 VARCHAR(64), width INT, height INT,
            category VARCHAR(128) DEFAULT '',
            split VARCHAR(32) DEFAULT 'unassigned',
            annotation_status VARCHAR(32) DEFAULT 'not_annotated',
            created_at DATETIME, updated_at DATETIME);
        CREATE TABLE annotations (
            id VARCHAR(32) PRIMARY KEY, project_id VARCHAR(32),
            image_id VARCHAR(32), ann_code VARCHAR(32), polygon TEXT,
            transcription TEXT DEFAULT '', orientation INT DEFAULT 0,
            ignore BOOLEAN DEFAULT 0, status VARCHAR(16) DEFAULT 'reviewed',
            source VARCHAR(32) DEFAULT 'human',
            ocr_hypotheses TEXT DEFAULT '[]',
            created_at DATETIME, updated_at DATETIME);
        INSERT INTO projects VALUES
            ('p1','P','',0,'2026-01-01','2026-01-01');
        INSERT INTO images VALUES
            ('i1','p1','f.png','/x/f.png','abc',10,10,'','',
             'not_annotated','2026-01-01','2026-01-01');
        INSERT INTO annotations
            (id,project_id,image_id,ann_code,polygon,transcription,status)
        VALUES
            ('a1','p1','i1','ann-000001','[[0,0],[1,0],[1,1]]','3000','reviewed'),
            ('a2','p1','i1','ann-000002','[[0,0],[1,0],[1,1]]','','reviewed'),
            ('a3','p1','i1','ann-000003','[[0,0],[1,0],[1,1]]','x','proposed'),
            ('a4','p1','i1','ann-000004','[[0,0],[1,0],[1,1]]','','ignored');
        """
    )
    con.commit()
    con.close()

    db = Database(db_path)
    db.init_db()

    # Backup created BEFORE the ALTERs, exactly once
    backups = list(tmp_path.glob("studio.db.bak-v1-*"))
    assert len(backups) == 1

    con = sqlite3.connect(db_path)
    ann_cols = {r[1] for r in con.execute("PRAGMA table_info(annotations)")}
    assert {
        "suggested_transcription", "geometry_status", "transcription_status",
        "text_presence", "provenance",
    } <= ann_cols
    img_cols = {r[1] for r in con.execute("PRAGMA table_info(images)")}
    assert {"geometry_complete", "transcription_complete"} <= img_cols

    rows = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT ann_code, geometry_status, transcription_status,"
            " text_presence FROM annotations"
        )
    }
    assert rows["ann-000001"] == ("reviewed", "reviewed", "text")
    assert rows["ann-000002"] == ("reviewed", "missing", "unknown")
    # a3 was typed ('x') but never reviewed: geometry proposed, presence text
    assert rows["ann-000003"] == ("proposed", "missing", "text")
    assert rows["ann-000004"] == ("ignored", "missing", "unknown")

    tables = {
        r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert "ocr_jobs" in tables
    # Phase 04 tables are additive and created by the same migration pass.
    assert {"datasets", "dataset_jobs", "dataset_versions"} <= tables
    version = con.execute(
        "SELECT value FROM meta WHERE key='schema_version'"
    ).fetchone()[0]
    assert version == str(SCHEMA_VERSION)
    con.close()

    # Idempotent: re-running init creates no further backup
    Database(db_path).init_db()
    assert len(list(tmp_path.glob("studio.db.bak-v*"))) == 1


def test_fresh_db_has_full_schema(tmp_path):
    db = Database(tmp_path / "fresh.db")
    db.init_db()
    con = sqlite3.connect(tmp_path / "fresh.db")
    ann_cols = {r[1] for r in con.execute("PRAGMA table_info(annotations)")}
    assert "geometry_status" in ann_cols
    tables = {
        r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert {"projects", "images", "annotations", "ocr_jobs", "meta",
            "datasets", "dataset_jobs", "dataset_versions"} <= tables
    con.close()
    assert not list(tmp_path.glob("studio.db.bak-*"))

# ------------------------------------------------------- clear Auto-OCR results

def seed_anns(client, image_id: str, specs: list[dict]) -> list[str]:
    """Insert annotation rows directly (bypasses the API so OCR-source rows
    can be seeded with exact review states)."""
    from backend.database.models import Annotation, Image
    from backend.services.annotations import next_ann_code, refresh_image_status

    db = client.app.state.database.session_factory()
    try:
        image = db.get(Image, image_id)
        assert image is not None
        ids: list[str] = []
        for spec in specs:
            ann = Annotation(
                project_id=image.project_id,
                image_id=image_id,
                ann_code=next_ann_code(db, image.project_id),
                polygon=json.dumps([[5, 5], [25, 5], [25, 20], [5, 20]]),
                source=spec.get("source", "ocr"),
                status=spec.get("status", "proposed"),
                geometry_status=spec.get("geometry_status", "proposed"),
                transcription_status=spec.get("transcription_status", "missing"),
                text_presence=spec.get("text_presence", "unknown"),
                transcription=spec.get("transcription", ""),
                provenance=json.dumps({"detector": spec.get("detector", "m1@1")}),
            )
            db.add(ann)
            db.commit()
            ids.append(ann.id)
        # selectin collections survive commit (expire_on_commit=False) —
        # expire so refresh_image_status sees the freshly inserted rows.
        db.refresh(image)
        refresh_image_status(db, image)
        db.commit()
        return ids
    finally:
        db.close()


def annotation_status(client, image_id: str) -> str:
    from backend.database.models import Image

    db = client.app.state.database.session_factory()
    try:
        return db.get(Image, image_id).annotation_status
    finally:
        db.close()


def test_clear_ocr_default_protection(client, project_id):
    img = upload(client, project_id, "clear1.png")
    seed_anns(client, img["id"], [
        {"detector": "m1@1"},                                     # plain → delete
        {"detector": "m1@1"},                                     # plain → delete
        {"status": "reviewed", "geometry_status": "reviewed",     # reviewed → keep
         "transcription_status": "reviewed", "transcription": "D1"},
        {"status": "rejected", "geometry_status": "rejected"},    # rejected → keep
        {"transcription": "TYPED"},                               # typed text → keep
        {"source": "human"},                                      # human → never touched
    ])
    r = client.delete(f"/api/images/{img['id']}/ocr-annotations",
                      params={"dry_run": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["dry_run"] is True
    assert d["will_delete"] == 2
    assert d["deleted"] == 0
    assert d["kept_ocr_reviewed"] == 3
    assert d["kept_human"] == 1
    assert d["by_detector"] == {"m1@1": 2}

    r = client.delete(f"/api/images/{img['id']}/ocr-annotations")
    assert r.status_code == 200, r.text
    assert r.json()["deleted"] == 2
    summary = client.get(f"/api/images/{img['id']}/review-summary").json()
    assert summary["total_annotations"] == 4


def test_clear_ocr_include_reviewed(client, project_id):
    img = upload(client, project_id, "clear2.png")
    seed_anns(client, img["id"], [
        {},
        {"detector": "m2@1"},
        {"status": "reviewed", "geometry_status": "reviewed",
         "transcription_status": "reviewed", "transcription": "OK"},
        {"source": "human"},
    ])
    r = client.delete(f"/api/images/{img['id']}/ocr-annotations",
                      params={"include_reviewed": True, "dry_run": True})
    d = r.json()
    assert d["will_delete"] == 3
    assert d["kept_ocr_reviewed"] == 0
    assert d["kept_human"] == 1

    r = client.delete(f"/api/images/{img['id']}/ocr-annotations",
                      params={"include_reviewed": True})
    assert r.json()["deleted"] == 3
    summary = client.get(f"/api/images/{img['id']}/review-summary").json()
    assert summary["total_annotations"] == 1


def test_clear_ocr_presence_choice_protected(client, project_id):
    img = upload(client, project_id, "clear3.png")
    seed_anns(client, img["id"], [
        {"text_presence": "text"},   # explicit presence → keep
        {"transcription_status": "unreadable"},  # unreadable mark → keep
        {},                          # plain → delete
    ])
    d = client.delete(f"/api/images/{img['id']}/ocr-annotations",
                      params={"dry_run": True}).json()
    assert d["will_delete"] == 1
    assert d["kept_ocr_reviewed"] == 2


def test_clear_ocr_404_unknown_image(client):
    r = client.delete("/api/images/does-not-exist/ocr-annotations")
    assert r.status_code == 404


def test_clear_ocr_409_active_job(client, project_id):
    from backend.database.models import OcrJob

    img = upload(client, project_id, "clear4.png")
    db = client.app.state.database.session_factory()
    db.add(OcrJob(project_id=project_id, image_id=img["id"],
                  status="queued", mode="det_only"))
    db.commit()
    db.close()
    r = client.delete(f"/api/images/{img['id']}/ocr-annotations")
    assert r.status_code == 409
    assert "cancel" in r.json()["detail"].lower()


def test_clear_ocr_refreshes_annotation_status(client, project_id):
    img = upload(client, project_id, "clear5.png")
    seed_anns(client, img["id"], [
        {"source": "human", "status": "reviewed",
         "geometry_status": "reviewed", "transcription_status": "reviewed"},
        {},
        {},
    ])
    assert annotation_status(client, img["id"]) == "in_progress"
    client.delete(f"/api/images/{img['id']}/ocr-annotations")
    # Only the reviewed human annotation remains → complete.
    assert annotation_status(client, img["id"]) == "complete"
