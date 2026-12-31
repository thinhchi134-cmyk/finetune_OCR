"""Regression tests: ann_code is unique WITHIN a project only.

Two projects can hold the same ann_code (per-project sequence). Annotation
resolution must never silently pick one:

* crop is resolved image-scoped (the preview URL carries the image id);
* CRUD-by-code with an ambiguous match is a hard 409 — never an arbitrary
  pick that would write/delete another project's annotation;
* the internal primary key (``AnnotationOut.id``) is the unambiguous CRUD
  reference and always resolves exactly.

Bug being fixed (found 2026-12-30): with a demo + a real project both holding
ann-000001…, every crop in the second project 404'd (broken preview) and
every PUT/DELETE/review/recognize landed on the FIRST project's annotation.
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app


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


def _two_projects_same_code(client):
    """One annotation per project; per-project codes collide at ann-000001."""
    refs = {}
    for tag, poly in (
        ("A", [[1, 1], [20, 1], [20, 12], [1, 12]]),
        ("B", [[5, 5], [30, 5], [30, 20], [5, 20]]),
    ):
        r = client.post("/api/projects", json={"name": f"Project {tag}"})
        assert r.status_code == 201
        pid = r.json()["id"]
        img = client.post(
            f"/api/projects/{pid}/images",
            files=[("files", (f"img_{tag}.png", make_png(), "image/png"))],
        ).json()[0]
        r = client.post(
            f"/api/images/{img['id']}/annotations",
            json={"polygon": poly, "transcription": tag, "status": "reviewed"},
        )
        assert r.status_code == 201, r.text
        out = r.json()
        refs[tag] = {"project": pid, "image": img["id"], **out}
    # The collision this whole file is about:
    assert refs["A"]["annotation_id"] == refs["B"]["annotation_id"] == "ann-000001"
    assert refs["A"]["id"] and refs["B"]["id"] and refs["A"]["id"] != refs["B"]["id"]
    return refs


def test_crop_is_image_scoped_when_codes_collide(client):
    refs = _two_projects_same_code(client)
    code = refs["A"]["annotation_id"]
    ra = client.get(f"/api/images/{refs['A']['image']}/crop",
                    params={"annotation_id": code})
    rb = client.get(f"/api/images/{refs['B']['image']}/crop",
                    params={"annotation_id": code})
    assert ra.status_code == 200 and ra.headers["content-type"] == "image/png"
    assert rb.status_code == 200 and rb.headers["content-type"] == "image/png"
    # Different polygons → different crops (each image resolves its own row).
    assert ra.content != rb.content


def test_crop_by_internal_id_is_never_cross_image(client):
    refs = _two_projects_same_code(client)
    r = client.get(f"/api/images/{refs['A']['image']}/crop",
                   params={"annotation_id": refs["B"]["id"]})
    assert r.status_code == 404


def test_put_by_internal_id_hits_the_right_project(client):
    refs = _two_projects_same_code(client)
    r = client.put(f"/api/annotations/{refs['B']['id']}",
                   json={"orientation": 90})
    assert r.status_code == 200
    doc_b = client.get(f"/api/images/{refs['B']['image']}/annotations").json()
    doc_a = client.get(f"/api/images/{refs['A']['image']}/annotations").json()
    assert doc_b["annotations"][0]["orientation"] == 90
    assert doc_a["annotations"][0]["orientation"] == 0  # A untouched


def test_put_with_ambiguous_code_is_409_not_wrong_project(client):
    refs = _two_projects_same_code(client)
    r = client.put(f"/api/annotations/{refs['A']['annotation_id']}",
                   json={"orientation": 90})
    assert r.status_code == 409
    # Nothing mutated anywhere.
    doc_a = client.get(f"/api/images/{refs['A']['image']}/annotations").json()
    doc_b = client.get(f"/api/images/{refs['B']['image']}/annotations").json()
    assert doc_a["annotations"][0]["orientation"] == 0
    assert doc_b["annotations"][0]["orientation"] == 0


def test_delete_ambiguous_code_409_then_internal_id_works(client):
    refs = _two_projects_same_code(client)
    code = refs["A"]["annotation_id"]
    assert client.delete(f"/api/annotations/{code}").status_code == 409
    r = client.delete(f"/api/annotations/{refs['B']['id']}")
    assert r.status_code == 204
    doc_b = client.get(f"/api/images/{refs['B']['image']}/annotations").json()
    doc_a = client.get(f"/api/images/{refs['A']['image']}/annotations").json()
    assert doc_b["annotations"] == []
    assert len(doc_a["annotations"]) == 1  # A survives


def test_ocr_review_ambiguous_code_is_409(client):
    refs = _two_projects_same_code(client)
    r = client.post(f"/api/annotations/{refs['A']['annotation_id']}/review",
                    json={"action": "ignore"})
    assert r.status_code == 409


def test_single_project_code_resolution_still_works(client):
    """Backwards compatibility: unique ann_code resolves as before."""
    refs = _two_projects_same_code(client)
    client.delete(f"/api/annotations/{refs['B']['id']}")
    client.delete(f"/api/projects/{refs['B']['project']}")
    code = refs["A"]["annotation_id"]
    r = client.put(f"/api/annotations/{code}", json={"ignore": True})
    assert r.status_code == 200
    assert r.json()["id"] == refs["A"]["id"]
    crop = client.get(f"/api/images/{refs['A']['image']}/crop",
                      params={"annotation_id": code})
    assert crop.status_code == 200