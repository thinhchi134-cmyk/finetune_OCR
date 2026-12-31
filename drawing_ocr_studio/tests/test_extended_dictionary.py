"""Extended recognition dictionary tests (Phase 06G+): materialize endpoint,
path safety, and validate/summary/export wiring for the append-only
pretrained+unsupported-chars dictionary.

Synthetic fixtures are explicitly TEST-ONLY data; no production annotations
are fabricated here. Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests/test_extended_dictionary.py -q
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.datasets.dictionary import dictionary_hash
from backend.main import create_app

FINAL = ("completed", "cancelled", "failed")
# TEST-ONLY synthetic dictionary (never confused with the pretrained one).
TEST_CHARS = [" "] + [str(d) for d in range(10)] + list("ABCXYZabcxyz") + \
    list("Ø.,:/-()")
VN_CHAR = "Đ"  # deliberately absent from TEST_CHARS -> drives the extension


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
    settings.ocr.worker_python = ""  # paddlex smoke test reports pending
    app = create_app(settings)
    with TestClient(app) as c:
        yield c, tmp_path / "workspace"


def upload(client, pid: str, name: str, data: bytes | None = None):
    if data is None:
        data = make_png()
    r = client.post(f"/api/projects/{pid}/images",
                    files=[("files", (name, data, "image/png"))])
    assert r.status_code == 201, r.text
    return r.json()[0]


def create_ann(client, image_id: str, polygon, **kw):
    r = client.post(f"/api/images/{image_id}/annotations",
                    json={"polygon": polygon, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def review(client, ann_id: str, action: str, **kw):
    r = client.post(f"/api/annotations/{ann_id}/review",
                    json={"action": action, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def wait_job(client, job_id: str, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/datasets/jobs/{job_id}").json()
        if job["status"] in FINAL:
            return job
        time.sleep(0.3)
    raise AssertionError("job did not finish in time")


def vn_project(client, transcription: str = VN_CHAR + "1") -> tuple:
    """Project with one fully reviewed annotation carrying `transcription`.
    TEST-ONLY synthetic data."""
    r = client.post("/api/projects", json={"name": "VND", "description": ""})
    pid = r.json()["id"]
    img = upload(client, pid, "vn.png", make_png(64, 32, (240, 240, 240)))
    sq = [[4, 4], [40, 4], [40, 16], [4, 16]]
    a = create_ann(client, img["id"], sq, transcription=transcription)
    review(client, a["annotation_id"], "set_presence", text_presence="text")
    review(client, a["annotation_id"], "accept_geometry")
    review(client, a["annotation_id"], "set_transcription",
           transcription=transcription)
    r = client.post(f"/api/images/{img['id']}/complete-review",
                    json={"confirm_geometry": True})
    assert r.status_code == 200, r.text
    return pid, img, a


BASE_CFG = {"split_strategy": "drawing_group", "seed": 42,
            "types": ["det", "rec"]}


def _unsupported_reasons(validation: dict) -> list[str]:
    return [w["reason"] for w in validation["warnings"]
            if str(w.get("reason", "")).startswith("unsupported_characters:")]


# ------------------------------------------------------------ materialize


def test_materialize_creates_append_only_dictionary(env):
    client, ws = env
    pid, _, _ = vn_project(client)
    r = client.post("/api/datasets/dictionary/materialize",
                    json={"project_ids": [pid]})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["added_characters"] == [VN_CHAR]
    assert res["pretrained_size"] == len(TEST_CHARS)
    assert res["size"] == len(TEST_CHARS) + 1
    assert res["append_only"] is True
    p = Path(res["path"])
    assert p.parent == ws / "dictionaries"
    chars = p.read_text(encoding="utf-8").splitlines()
    # append-only: pretrained order first, then the new chars sorted
    assert chars == TEST_CHARS + [VN_CHAR]
    assert res["hash"] == dictionary_hash(chars)
    # idempotent: same dataset -> same file, same hash
    r2 = client.post("/api/datasets/dictionary/materialize",
                     json={"project_ids": [pid]})
    assert r2.status_code == 200, r2.text
    assert r2.json()["path"] == res["path"]
    assert r2.json()["hash"] == res["hash"]


def test_materialize_without_unsupported_chars_is_409(env):
    client, _ = env
    pid, _, _ = vn_project(client, transcription="ABC1")
    r = client.post("/api/datasets/dictionary/materialize",
                    json={"project_ids": [pid]})
    assert r.status_code == 409


def test_materialize_excludes_unrepresentable_control_chars(env):
    client, _ = env
    pid, _, _ = vn_project(client, transcription=VN_CHAR + "\n1")
    r = client.post("/api/datasets/dictionary/materialize",
                    json={"project_ids": [pid]})
    assert r.status_code == 200, r.text
    res = r.json()
    # U+000A cannot round-trip a line-based dictionary -> excluded, reported
    assert res["added_characters"] == [VN_CHAR]
    assert res["size"] == len(TEST_CHARS) + 1
    unrep = res["unrepresentable_characters"]
    assert "\n" in unrep and unrep["\n"]["codepoint"] == "U+000A"
    # no phantom empty lines in the materialized file
    raw = Path(res["path"]).read_text(encoding="utf-8").splitlines()
    assert "" not in raw
    assert raw == TEST_CHARS + [VN_CHAR]
    # validation still honestly flags U+000A with the extended dictionary
    v = client.post("/api/datasets/validate",
                    json={"project_ids": [pid], **BASE_CFG,
                          "dictionary": {"mode": "imported",
                                         "path": res["path"]}}).json()
    assert any("\n" in x for x in _unsupported_reasons(v))


# ------------------------------------------------- validate / summary wiring


def test_validate_and_summary_use_extended_dictionary(env):
    client, _ = env
    pid, _, _ = vn_project(client)
    base = {"project_ids": [pid], **BASE_CFG}
    v1 = client.post("/api/datasets/validate", json=base).json()
    assert any(VN_CHAR in x for x in _unsupported_reasons(v1))

    ext = client.post("/api/datasets/dictionary/materialize",
                      json={"project_ids": [pid]}).json()
    cfg2 = {**base, "dictionary": {"mode": "imported", "path": ext["path"]}}
    v2 = client.post("/api/datasets/validate", json=cfg2).json()
    assert not _unsupported_reasons(v2)

    s0 = client.get(f"/api/projects/{pid}/dataset-summary").json()
    assert s0["dictionary"]["source"] == "pretrained"
    assert s0["eligible_recognition_samples"] == 0
    s1 = client.get(f"/api/projects/{pid}/dataset-summary",
                    params={"dictionary_path": ext["path"]}).json()
    assert s1["dictionary"]["source"] == "imported"
    assert s1["dictionary"]["path"] == ext["path"]
    assert s1["dictionary"]["size"] == len(TEST_CHARS) + 1
    assert s1["eligible_recognition_samples"] == 1


def test_imported_dictionary_outside_dictionaries_dir_rejected(env, tmp_path):
    client, _ = env
    pid, _, _ = vn_project(client)
    outside = tmp_path / "evil.txt"
    outside.write_text("\n".join(TEST_CHARS + [VN_CHAR]) + "\n", encoding="utf-8")
    r = client.post("/api/datasets/validate", json={
        "project_ids": [pid], "types": ["rec"],
        "dictionary": {"mode": "imported", "path": str(outside)}})
    assert r.status_code == 400
    assert "dictionaries directory" in r.json()["detail"]


# ------------------------------------------------------------ export wiring


def test_export_uses_extended_dictionary(env):
    client, _ = env
    pid, _, _ = vn_project(client)
    ext = client.post("/api/datasets/dictionary/materialize",
                      json={"project_ids": [pid]}).json()
    r = client.post("/api/datasets/export", json={
        "dataset_name": "VNDS", "version": "v1", "project_ids": [pid],
        **BASE_CFG,
        "dictionary": {"mode": "imported", "path": ext["path"]}})
    assert r.status_code == 200, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "completed", job["error"]
    d = Path(job["dataset_dir"])
    dict_chars = (d / "rec" / "character_dictionary.txt").read_text(
        encoding="utf-8").splitlines()
    assert dict_chars == TEST_CHARS + [VN_CHAR]
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["character_dictionary_hash"] == ext["hash"]
    # the formerly-unsupported annotation is now exported as a rec label line
    # (line format: images/text_NNNNNN.png<TAB>transcription)
    rec_lines: list[str] = []
    for split in ("train", "val", "test"):
        f = d / "rec" / f"{split}.txt"
        if f.exists():
            rec_lines += f.read_text(encoding="utf-8").splitlines()
    assert len(rec_lines) == 1
    assert rec_lines[0].endswith("\t" + VN_CHAR + "1")
    assert rec_lines[0].startswith("images/text_")