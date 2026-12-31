"""Polygon auto-repair tests (Phase 06G+): only self-intersecting and
out-of-bounds polygons are refit, repairs stay within the original extent,
statuses/review flags are untouched, other geometry errors are reported but
left alone, and the operation is idempotent.

Synthetic fixtures are explicitly TEST-ONLY data. Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests/test_polygon_repair.py -q
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app

TEST_CHARS = [" "] + [str(d) for d in range(10)] + list("ABCXYZabcxyz")

# Asymmetric bowtie: the two lobes have different areas, so the shoelace
# area is non-zero and validate_geometry reaches polygon_self_intersection
# (a perfectly symmetric bowtie would be polygon_zero_area instead).
BOWTIE = [[10, 10], [110, 90], [110, 10], [10, 110]]
OOB = [[-20, 30], [150, 30], [150, 90], [-20, 90]]
GOOD = [[20, 120], [120, 120], [120, 160], [20, 160]]


def make_png(width: int = 200, height: int = 200) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _synthetic_inference_yml() -> str:
    lines = ["Global:", "  model_name: TEST-ONLY", "PostProcess:",
             "  name: CTCLabelDecode", "  character_dict:"]
    for ch in TEST_CHARS:
        lines.append("  - ' '" if ch == " " else f"  - {ch}")
    return "\n".join(lines) + "\n"


@pytest.fixture()
def env(tmp_path):
    settings = Settings(workspace=tmp_path / "workspace")
    model_root = tmp_path / "models" / "PP-OCRv5_server_rec"
    model_root.mkdir(parents=True)
    (model_root / "inference.yml").write_text(_synthetic_inference_yml(),
                                              encoding="utf-8")
    settings.ocr.model_root = str(tmp_path / "models")
    settings.ocr.worker_python = ""
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def _project_with_image(client, w: int = 200, h: int = 200):
    pid = client.post("/api/projects", json={"name": "REPAIR", "description": ""}
                      ).json()["id"]
    r = client.post(f"/api/projects/{pid}/images",
                    files=[("files", ("p.png", make_png(w, h), "image/png"))])
    assert r.status_code == 201, r.text
    return pid, r.json()[0]


def _new_ann(client, image_id: str, poly) -> dict:
    rr = client.post(f"/api/images/{image_id}/annotations", json={"polygon": poly})
    assert rr.status_code == 201, rr.text
    return rr.json()


def _poly(ann: dict) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in ann["polygon"]]


def test_repair_self_intersection_and_out_of_bounds(env):
    client = env
    pid, img = _project_with_image(client)
    a1 = _new_ann(client, img["id"], BOWTIE)
    a2 = _new_ann(client, img["id"], OOB)
    a3 = _new_ann(client, img["id"], GOOD)

    s0 = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s0["bad_polygon_count"] == 2
    before = {x["id"]: x for x in
              client.get(f"/api/images/{img['id']}/annotations").json()["annotations"]}

    res = client.post(f"/api/projects/{pid}/repair-polygons")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["checked"] == 3
    assert body["bad_found"] == 2
    assert body["repaired"] == 2
    assert body["unrepairable"] == 0
    assert body["by_reason"].get("polygon_self_intersection") == 1
    assert body["by_reason"].get("polygon_out_of_bounds") == 1

    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    by = {x["annotation_id"]: x for x in doc["annotations"]}

    # bowtie repaired by hull reorder: same four vertices, simple polygon
    fixed1 = _poly(by[a1["annotation_id"]])
    assert sorted(map(tuple, fixed1)) == sorted(tuple(p) for p in BOWTIE)
    assert by[a1["annotation_id"]]["provenance"]["polygon_repair"]["strategy"] == "hull_refit"
    # out-of-bounds repaired by clamping into [0, width]
    fixed2 = _poly(by[a2["annotation_id"]])
    assert min(p[0] for p in fixed2) == 0.0
    assert max(p[0] for p in fixed2) <= 200.0
    assert fixed2 != [[float(x), float(y)] for x, y in OOB]
    # good annotation untouched; review/status/presence flags untouched everywhere
    assert _poly(by[a3["annotation_id"]]) == [[float(x), float(y)] for x, y in GOOD]
    for x in doc["annotations"]:
        b = before[x["id"]]
        assert x["geometry_status"] == b["geometry_status"]
        assert x["transcription_status"] == b["transcription_status"]
        assert x["text_presence"] == b["text_presence"]
        assert x["status"] == b["status"]

    s1 = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s1["bad_polygon_count"] == 0

    # idempotent: second run finds nothing
    res2 = client.post(f"/api/projects/{pid}/repair-polygons")
    assert res2.status_code == 200, res2.text
    assert res2.json()["bad_found"] == 0
    assert res2.json()["repaired"] == 0


def test_unrepairable_polygon_reported(env):
    client = env
    pid, img = _project_with_image(client)
    outside = [[300, 300], [400, 300], [400, 400], [300, 400]]  # beyond 200x200
    a = _new_ann(client, img["id"], outside)

    res = client.post(f"/api/projects/{pid}/repair-polygons")
    body = res.json()
    assert body["bad_found"] == 1
    assert body["repaired"] == 0
    assert body["unrepairable"] == 1
    item = body["unrepairable_items"][0]
    assert item["annotation_id"] == a["annotation_id"]
    assert item["note"]

    # polygon left exactly as-is for manual fixing
    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    ann = next(x for x in doc["annotations"] if x["id"] == a["id"])
    assert _poly(ann) == [[float(x), float(y)] for x, y in outside]
    s = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s["bad_polygon_count"] == 1


def test_other_geometry_errors_untouched(env):
    client = env
    pid, img = _project_with_image(client)
    collinear = [[10, 10], [50, 50], [90, 90]]  # polygon_zero_area
    a = _new_ann(client, img["id"], collinear)

    s0 = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s0["bad_polygon_count"] == 0  # zero-area is NOT machine-repairable

    res = client.post(f"/api/projects/{pid}/repair-polygons")
    body = res.json()
    assert body["bad_found"] == 0
    assert body["other_geometry_errors_untouched"] == {"polygon_zero_area": 1}

    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    ann = next(x for x in doc["annotations"] if x["id"] == a["id"])
    assert _poly(ann) == [[float(x), float(y)] for x, y in collinear]


def test_repair_includes_rejected_annotations(env):
    client = env
    pid, img = _project_with_image(client)
    a = _new_ann(client, img["id"], BOWTIE)
    r = client.post(f"/api/annotations/{a['annotation_id']}/review",
                    json={"action": "reject_geometry"})
    assert r.status_code == 200, r.text

    res = client.post(f"/api/projects/{pid}/repair-polygons")
    body = res.json()
    assert body["repaired"] == 1
    assert body["repaired_items"][0]["status"] == "rejected"

    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    ann = next(x for x in doc["annotations"] if x["id"] == a["id"])
    assert ann["status"] == "rejected"  # status untouched, geometry fixed
    assert _poly(ann) != [[float(x), float(y)] for x, y in BOWTIE]


def test_repair_unknown_project(env):
    r = env.post("/api/projects/nope123/repair-polygons")
    assert r.status_code == 404