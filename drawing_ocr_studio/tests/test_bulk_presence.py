"""Batch text-presence confirmation tests (Phase 06G+): the endpoint only
fills presence="text" for human-reviewed annotations with non-empty
transcriptions and never overwrites explicit presence choices.

Synthetic fixtures are explicitly TEST-ONLY data. Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests/test_bulk_presence.py -q
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app

# TEST-ONLY synthetic dictionary (never confused with the pretrained one).
TEST_CHARS = [" "] + [str(d) for d in range(10)] + list("ABCXYZabcxyz") + \
    list("Ø.,:/-()")
VN_CHAR = "Đ"  # deliberately absent from TEST_CHARS


def make_png(width: int = 64, height: int = 32, color=(255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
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


def review(client, ann_id: str, action: str, **kw):
    r = client.post(f"/api/annotations/{ann_id}/review",
                    json={"action": action, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def test_batch_confirm_presence_buckets(env):
    client = env
    pid = client.post("/api/projects", json={"name": "PRES", "description": ""}
                      ).json()["id"]
    r = client.post(f"/api/projects/{pid}/images",
                    files=[("files", ("p.png", make_png(64, 160), "image/png"))])
    img = r.json()[0]
    sq = [[4, 4], [40, 4], [40, 16], [4, 16]]

    def new_ann(y: int):
        # Created WITHOUT transcription: mirrors the real Auto-OCR flow
        # (empty transcription + presence "unknown", filled in by review).
        poly = [[4, y], [40, y], [40, y + 10], [4, y + 10]]
        rr = client.post(f"/api/images/{img['id']}/annotations",
                         json={"polygon": poly})
        assert rr.status_code == 201, rr.text
        return rr.json()

    # a: fully reviewed, presence unknown -> THE one to confirm
    a = new_ann(4)
    review(client, a["annotation_id"], "set_transcription", transcription="123")
    review(client, a["annotation_id"], "accept_geometry")
    # b: never reviewed
    b = new_ann(20)
    # c: geometry reviewed, transcription unreadable
    c = new_ann(36)
    review(client, c["annotation_id"], "accept_geometry")
    review(client, c["annotation_id"], "mark_unreadable")
    # d: reviewed but transcription emptied later via PUT
    d = new_ann(52)
    review(client, d["annotation_id"], "set_transcription", transcription="789")
    review(client, d["annotation_id"], "accept_geometry")
    rr = client.put(f"/api/annotations/{d['id']}", json={"transcription": ""})
    assert rr.status_code == 200, rr.text
    # e: reviewed, presence already text, unsupported char (stays REC-ineligible)
    e = new_ann(68)
    review(client, e["annotation_id"], "set_transcription", transcription=VN_CHAR)
    review(client, e["annotation_id"], "accept_geometry")
    review(client, e["annotation_id"], "set_presence", text_presence="text")
    # f/g: reviewed with explicit human presence choices -> never overwritten
    f = new_ann(84)
    review(client, f["annotation_id"], "set_transcription", transcription="456")
    review(client, f["annotation_id"], "accept_geometry")
    review(client, f["annotation_id"], "mark_ambiguous")
    g = new_ann(100)
    review(client, g["annotation_id"], "set_transcription", transcription="456")
    review(client, g["annotation_id"], "accept_geometry")
    review(client, g["annotation_id"], "set_presence", text_presence="non_text")
    # h: ignored
    h = new_ann(116)
    review(client, h["annotation_id"], "set_transcription", transcription="456")
    review(client, h["annotation_id"], "accept_geometry")
    review(client, h["annotation_id"], "ignore")
    # i: rejected geometry
    i = new_ann(132)
    review(client, i["annotation_id"], "reject_geometry")

    # summary counts exactly one confirmation candidate
    s0 = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s0["presence_unconfirmed_count"] == 1
    assert s0["eligible_recognition_samples"] == 0

    res = client.post(f"/api/projects/{pid}/confirm-presence")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["updated"] == 1
    assert body["skipped"].get("presence_already_text") == 1
    assert body["skipped"].get("presence_explicit_other") == 2
    assert body["skipped"].get("ignored") == 1
    assert body["skipped"].get("empty_transcription") == 1
    # b (created reviewed w/o transcription -> trans "missing") + c (unreadable)
    assert body["skipped"].get("transcription_not_reviewed") == 2
    assert sum(body["skipped"].values()) == 8  # 9 annotations - 1 updated

    doc = client.get(f"/api/images/{img['id']}/annotations").json()
    by = {x["transcription"]: x for x in doc["annotations"]}
    assert by["123"]["text_presence"] == "text"          # a confirmed
    assert by[VN_CHAR]["text_presence"] == "text"        # e untouched (already)
    amb = [x for x in doc["annotations"] if x["text_presence"] == "ambiguous"]
    assert len(amb) == 1                                 # f untouched
    nt = [x for x in doc["annotations"] if x["text_presence"] == "non_text"]
    assert len(nt) == 1                                 # g untouched

    # idempotent: nothing left to confirm
    res2 = client.post(f"/api/projects/{pid}/confirm-presence")
    assert res2.json()["updated"] == 0

    s1 = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s1["presence_unconfirmed_count"] == 0
    assert s1["eligible_recognition_samples"] == 1  # only a (e has unsupported char)


def test_confirm_presence_unknown_project(env):
    client = env
    r = client.post("/api/projects/nope123/confirm-presence")
    assert r.status_code == 404