"""Backend API tests for Studio Phase 01-02.

Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests -q
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app

FIXTURES = __import__("pathlib").Path(__file__).resolve().parent / "fixtures"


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
def project_id(client) -> str:
    r = client.post("/api/projects", json={"name": "Test project", "description": "d"})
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


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_project_crud(client):
    r = client.post("/api/projects", json={"name": "P1"})
    assert r.status_code == 201
    pid = r.json()["id"]
    r = client.put(f"/api/projects/{pid}", json={"name": "P1 renamed", "archived": True})
    assert r.status_code == 200
    assert r.json()["name"] == "P1 renamed"
    assert r.json()["archived"] is True
    # Archived projects hidden by default.
    r = client.get("/api/projects")
    assert all(p["id"] != pid for p in r.json())
    r = client.get("/api/projects", params={"include_archived": True})
    assert any(p["id"] == pid for p in r.json())


def test_upload_records_metadata_and_preserves_resolution(client, project_id):
    img = upload(client, project_id, data=make_png(640, 480))
    assert img["width"] == 640
    assert img["height"] == 480
    assert len(img["sha256"]) == 64
    assert img["annotation_status"] == "not_annotated"
    assert img["split"] == "unassigned"
    # Original file served unchanged.
    r = client.get(f"/api/images/{img['id']}/file")
    assert r.status_code == 200
    assert r.content == make_png(640, 480)


def test_upload_rejects_unsupported_type(client, project_id):
    r = client.post(
        f"/api/projects/{project_id}/images",
        files=[("files", ("bad.tiff", make_png(), "image/tiff"))],
    )
    assert r.status_code == 400


def test_duplicate_sha_is_deduplicated_on_disk(client, project_id):
    data = make_png(100, 50)
    a = upload(client, project_id, "a.png", data)
    b = upload(client, project_id, "b.png", data)
    assert a["sha256"] == b["sha256"]


def test_annotation_lifecycle(client, project_id):
    img = upload(client, project_id)
    iid = img["id"]

    # Create
    poly = [[10.0, 5.0], [40.0, 5.0], [40.0, 20.0], [10.0, 20.0]]
    r = client.post(
        f"/api/images/{iid}/annotations",
        json={"polygon": poly, "transcription": "T1.SW11"},
    )
    assert r.status_code == 201
    ann = r.json()
    assert ann["annotation_id"] == "ann-000001"
    assert ann["status"] == "reviewed"
    assert ann["source"] == "human"

    # Second annotation gets the next stable code.
    r2 = client.post(
        f"/api/images/{iid}/annotations",
        json={"polygon": poly, "transcription": "3000"},
    )
    assert r2.json()["annotation_id"] == "ann-000002"

    # Update transcription (stored verbatim, unicode preserved).
    r = client.put(
        f"/api/annotations/ann-000001", json={"transcription": "GĐ1-β (2000)"}
    )
    assert r.status_code == 200
    assert r.json()["transcription"] == "GĐ1-β (2000)"

    # Master document schema 2.0 (Phase 03 fields are additive)
    r = client.get(f"/api/images/{iid}/annotations")
    doc = r.json()
    assert doc["schema_version"] == "2.0"
    assert doc["image_id"] == iid
    assert doc["image_path"] == "images/" + img["filename"]
    assert len(doc["annotations"]) == 2

    # Delete one; codes of others stay stable.
    r = client.delete("/api/annotations/ann-000001")
    assert r.status_code == 204
    r = client.get(f"/api/images/{iid}/annotations")
    codes = [a["annotation_id"] for a in r.json()["annotations"]]
    assert codes == ["ann-000002"]

    # Image status tracking.
    r = client.get(f"/api/images/{iid}")
    assert r.json()["annotation_status"] == "complete"


def test_annotation_validation(client, project_id):
    img = upload(client, project_id)
    iid = img["id"]
    # Too few points -> 422
    r = client.post(f"/api/images/{iid}/annotations", json={"polygon": [[0, 0], [1, 1]]})
    assert r.status_code == 422
    # Bad orientation -> 422
    r = client.post(
        f"/api/images/{iid}/annotations",
        json={"polygon": [[0, 0], [1, 0], [1, 1]], "orientation": 45},
    )
    assert r.status_code == 422


def test_crop_endpoint(client, project_id):
    img = upload(client, project_id)
    iid = img["id"]
    r = client.post(
        f"/api/images/{iid}/annotations",
        json={
            "polygon": [[5.0, 5.0], [50.0, 5.0], [50.0, 25.0], [5.0, 25.0]],
            "transcription": "hello",
        },
    )
    code = r.json()["annotation_id"]
    r = client.get(f"/api/images/{iid}/crop", params={"annotation_id": code})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Orientation override rotates the crop 90 degrees (width/height swap).
    r0 = client.get(f"/api/images/{iid}/crop", params={"annotation_id": code})
    r90 = client.get(
        f"/api/images/{iid}/crop",
        params={"annotation_id": code, "orientation": 90},
    )
    im0 = Image.open(io.BytesIO(r0.content))
    im90 = Image.open(io.BytesIO(r90.content))
    assert im0.size[0] == im90.size[1]
    assert im0.size[1] == im90.size[0]


def test_split_and_category_assignment(client, project_id):
    img = upload(client, project_id)
    r = client.put(
        f"/api/images/{img['id']}", json={"category": "pile-layout", "split": "train"}
    )
    assert r.status_code == 200
    assert r.json()["category"] == "pile-layout"
    assert r.json()["split"] == "train"
    # Filter by split.
    r = client.get(f"/api/projects/{project_id}/images", params={"split": "train"})
    assert len(r.json()) == 1
    r = client.get(f"/api/projects/{project_id}/images", params={"split": "test"})
    assert len(r.json()) == 0


def test_search_filter(client, project_id):
    upload(client, project_id, "pile_layout_a.png")
    upload(client, project_id, "drawing_b.png")
    r = client.get(f"/api/projects/{project_id}/images", params={"search": "pile"})
    assert len(r.json()) == 1
    assert "pile" in r.json()[0]["filename"]


def test_project_export_contains_all_images(client, project_id):
    img = upload(client, project_id)
    client.post(
        f"/api/images/{img['id']}/annotations",
        json={"polygon": [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0]], "transcription": "x"},
    )
    r = client.get(f"/api/projects/{project_id}/export/master_annotations.json")
    assert r.status_code == 200
    doc = r.json()
    assert doc["schema_version"] == "2.0"
    assert doc["project_id"] == project_id
    assert len(doc["images"]) == 1
    assert doc["images"][0]["annotations"][0]["transcription"] == "x"


def test_projects_do_not_mix_data(client):
    p1 = client.post("/api/projects", json={"name": "One"}).json()["id"]
    p2 = client.post("/api/projects", json={"name": "Two"}).json()["id"]
    upload(client, p1)
    r = client.get(f"/api/projects/{p2}/images")
    assert r.json() == []
    r = client.get(f"/api/projects/{p2}/export/master_annotations.json")
    assert r.json()["images"] == []