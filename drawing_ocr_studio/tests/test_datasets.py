"""Phase 04 backend tests: eligibility, validation, splitting, dictionary,
export mechanics, integrity, cancellation, immutability.

Synthetic fixtures are explicitly TEST-ONLY data; no production annotations
are fabricated here. Run from drawing_ocr_studio/:
    backend/.venv/Scripts/python.exe -m pytest tests -q
"""
from __future__ import annotations

import io
import json
import time
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.datasets import exporter
from backend.datasets.dictionary import load_pretrained_dictionary
from backend.datasets.eligibility import (
    detection_eligible,
    has_self_intersection,
    polygon_valid,
    recognition_eligible,
)
from backend.datasets.splitting import assign_splits
from backend.main import create_app
from backend.services.crop import extract_crop

FINAL = ("completed", "cancelled", "failed")
# TEST-ONLY synthetic dictionary (never confused with the pretrained one).
TEST_CHARS = [" "] + [str(d) for d in range(10)] + list("ABCXYZabcxyz") + \
    list("Ø.,:/-()")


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
def client(tmp_path):
    settings = Settings(workspace=tmp_path / "workspace")
    model_root = tmp_path / "models" / "PP-OCRv5_server_rec"
    model_root.mkdir(parents=True)
    (model_root / "inference.yml").write_text(_synthetic_inference_yml(),
                                              encoding="utf-8")
    settings.ocr.model_root = str(tmp_path / "models")
    settings.ocr.worker_python = ""  # paddlex smoke test reports pending
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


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


def confirm_geometry(client, image_id: str):
    r = client.post(f"/api/images/{image_id}/complete-review",
                    json={"confirm_geometry": True})
    return r


def ready_project(client) -> dict:
    """Project with: img1 geometry-complete (reviewed anns + rejected +
    ignored), img2 geometry-INCOMPLETE but rec-eligible ann, img3 complete.
    TEST-ONLY synthetic data."""
    r = client.post("/api/projects", json={"name": "DS", "description": ""})
    pid = r.json()["id"]
    # Distinct pixels per image: identical hashes would (correctly) trip the
    # leakage check under group splitting.
    img1 = upload(client, pid, "a.png", make_png(64, 32, (255, 255, 255)))
    img2 = upload(client, pid, "b.png", make_png(64, 32, (200, 200, 200)))
    img3 = upload(client, pid, "c.png", make_png(64, 32, (128, 128, 128)))
    sq = [[4, 4], [40, 4], [40, 16], [4, 16]]
    sq2 = [[6, 20], [50, 20], [50, 30], [6, 30]]

    a1 = create_ann(client, img1["id"], sq, transcription="123")
    review(client, a1["annotation_id"], "set_presence", text_presence="text")
    review(client, a1["annotation_id"], "accept_geometry")
    review(client, a1["annotation_id"], "set_transcription", transcription="123")

    a2 = create_ann(client, img1["id"], sq2, transcription="")
    review(client, a2["annotation_id"], "set_presence", text_presence="text")
    review(client, a2["annotation_id"], "accept_geometry")  # reviewed, no transcription

    a3 = create_ann(client, img1["id"], [[8, 8], [20, 8], [20, 14], [8, 14]],
                    transcription="BAD")
    review(client, a3["annotation_id"], "set_presence", text_presence="text")
    review(client, a3["annotation_id"], "accept_geometry")
    review(client, a3["annotation_id"], "reject_geometry")

    a4 = create_ann(client, img1["id"], [[4, 4], [10, 4], [10, 8], [4, 8]],
                    transcription="IGN")
    review(client, a4["annotation_id"], "set_presence", text_presence="text")
    review(client, a4["annotation_id"], "ignore")

    assert confirm_geometry(client, img1["id"]).status_code == 200

    b1 = create_ann(client, img2["id"], sq, transcription="Ø600")
    review(client, b1["annotation_id"], "set_presence", text_presence="text")
    review(client, b1["annotation_id"], "accept_geometry")
    review(client, b1["annotation_id"], "set_transcription", transcription="Ø600")
    # img2 stays geometry-INCOMPLETE (b2 proposed blocks confirmation).
    create_ann(client, img2["id"], sq2, transcription="x")

    c1 = create_ann(client, img3["id"], sq, transcription="ABC-1")
    review(client, c1["annotation_id"], "set_presence", text_presence="text")
    review(client, c1["annotation_id"], "accept_geometry")
    review(client, c1["annotation_id"], "set_transcription", transcription="ABC-1")
    assert confirm_geometry(client, img3["id"]).status_code == 200
    return {"pid": pid, "img1": img1, "img2": img2, "img3": img3,
            "a1": a1, "a2": a2, "a3": a3, "a4": a4, "b1": b1, "c1": c1}


def wait_job(client, job_id: str, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/datasets/jobs/{job_id}").json()
        if job["status"] in FINAL:
            return job
        time.sleep(0.3)
    raise AssertionError("job did not finish in time")


def export(client, pid: str, version="v1", **kw) -> dict:
    payload = {"dataset_name": "DS", "version": version, "project_ids": [pid],
               "types": ["det", "rec"], "split_strategy": "drawing_group",
               "seed": 42, **kw}
    r = client.post("/api/datasets/export", json=payload)
    assert r.status_code == 200, r.text
    return wait_job(client, r.json()["job_id"])


# ------------------------------------------------------------ unit: eligibility


def _ann(**kw):
    base = dict(status="reviewed", ignore=False, geometry_status="reviewed",
                text_presence="text", transcription_status="reviewed",
                transcription="123", orientation=0,
                polygon=[[4, 4], [40, 4], [40, 16], [4, 16]])
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_detection_eligibility_rules():
    assert detection_eligible(_ann())[0]
    assert not detection_eligible(_ann(geometry_status="proposed"))[0]
    assert not detection_eligible(_ann(status="rejected"))[0]
    assert not detection_eligible(_ann(ignore=True))[0]
    assert not detection_eligible(_ann(text_presence="unknown"))[0]
    # reviewed text WITHOUT transcription is still DET-eligible
    assert detection_eligible(
        _ann(transcription_status="missing", transcription=""))[0]
    ok, code = detection_eligible(_ann(polygon=[[0, 0], [2, 0], [1, 2]]))
    assert not ok and code == "polygon_degenerate_area"


def test_recognition_eligibility_rules():
    assert recognition_eligible(_ann())[0]
    assert not recognition_eligible(_ann(transcription_status="proposed"))[0]
    assert not recognition_eligible(_ann(transcription=""))[0]
    assert not recognition_eligible(_ann(orientation=45))[0]
    ok, code = recognition_eligible(_ann(transcription="ơ"), {"1", "2"})
    assert not ok and code.startswith("unsupported_characters")


def test_polygon_validation_and_self_intersection():
    ok, _ = polygon_valid([[0, 0], [10, 0], [10, 10], [0, 10]], 64, 32)
    assert ok
    assert not polygon_valid([[0, 0], [10, 0], [10, 0]])[0]  # zero area
    assert not polygon_valid([[0, 0], [10, 0], [10, 10], [0, 10]], 8, 8)[0]
    assert not has_self_intersection([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert has_self_intersection([[0, 0], [10, 10], [10, 0], [0, 10]])


def test_dictionary_parser_unquotes_yaml_scalars(tmp_path):
    yml = tmp_path / "PP-OCRv5_server_rec"
    yml.mkdir()
    (yml / "inference.yml").write_text(_synthetic_inference_yml(), encoding="utf-8")
    chars = load_pretrained_dictionary(str(tmp_path), "PP-OCRv5_server_rec")
    assert "0" in chars and " " in chars and "Ø" in chars
    assert all(not c.startswith("'") for c in chars)


# ------------------------------------------------------------ unit: splitting


def _snap_images(n: int, projects: int = 1, same_hash: bool = False) -> list:
    out = []
    for i in range(n):
        out.append({"id": f"i{i}", "project_id": f"p{i % projects}",
                    "filename": f"f{i}.png", "stored_path": f"/x/f{i}.png",
                    "sha256": "same" if same_hash else f"h{i}",
                    "width": 64, "height": 32, "category": "",
                    "split": "unassigned", "geometry_complete": True,
                    "transcription_complete": False})
    return out


def test_split_drawing_group_is_deterministic():
    imgs = _snap_images(6)
    a = assign_splits(imgs, "drawing_group", {"train": 0.7, "val": 0.15,
                                               "test": 0.15}, 7)
    b = assign_splits(imgs, "drawing_group", {"train": 0.7, "val": 0.15,
                                               "test": 0.15}, 7)
    assert a["assignments"] == b["assignments"]
    assert set(a["assignments"].values()) <= {"train", "val", "test"}


def test_split_manual_maps_validation_alias():
    imgs = _snap_images(3)
    imgs[0]["split"] = "train"
    imgs[1]["split"] = "validation"
    imgs[2]["split"] = "unassigned"
    plan = assign_splits(imgs, "manual", {"train": 1 / 3, "val": 1 / 3,
                                          "test": 1 / 3}, 0)
    assert plan["assignments"]["i0"] == "train"
    assert plan["assignments"]["i1"] == "val"
    assert plan["assignments"]["i2"] == "unassigned"
    assert any(w["reason"] == "split_unassigned" for w in plan["warnings"])


def test_split_project_group_isolation():
    imgs = _snap_images(6, projects=3)
    plan = assign_splits(imgs, "project_group", {"train": 0.7, "val": 0.15,
                                                 "test": 0.15}, 5)
    assert not plan["leakage_errors"]
    for p in ("p0", "p1", "p2"):
        splits = {plan["assignments"][i["id"]] for i in imgs
                  if i["project_id"] == p}
        assert len(splits) == 1


def test_split_duplicate_hash_leakage_detected():
    imgs = _snap_images(2, same_hash=True)
    plan = assign_splits(imgs, "drawing_group", {"train": 0.5, "val": 0.5,
                                                 "test": 0.0}, 1)
    assert any(e["reason"] == "duplicate_image_hash_across_partitions"
               for e in plan["leakage_errors"])


# ------------------------------------------------------------- crop mechanics


def test_crop_orientation_rotation():
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    poly = [[10, 10], [70, 10], [70, 30], [10, 30]]
    c0 = extract_crop(img, poly, 0)
    c90 = extract_crop(img, poly, 90)
    assert (c0.shape[0], c0.shape[1]) != (c90.shape[0], c90.shape[1])


# ------------------------------------------------------------------ API flow


def test_dataset_summary_counts(client):
    data = ready_project(client)
    s = client.get(f"/api/projects/{data['pid']}/dataset-summary").json()
    assert s["total_drawings"] == 3
    assert s["geometry_complete_drawings"] == 2
    assert s["reviewed_geometry_count"] == 5  # a1,a2,b2,b1,c1 (manual default)
    assert s["rejected_annotation_count"] == 1
    assert s["ignored_annotation_count"] == 1
    assert s["eligible_detection_images"] == 2
    assert s["eligible_recognition_samples"] == 4  # a1, b1, b2, c1


def test_validate_and_preview_split(client):
    data = ready_project(client)
    v = client.post("/api/datasets/validate",
                    json={"project_ids": [data["pid"]]}).json()
    assert v["status"] in ("validation_passed", "validation_passed_with_warnings")
    assert not v["blocking_errors"]
    p = client.post("/api/datasets/preview-split",
                    json={"project_ids": [data["pid"]],
                          "split_strategy": "drawing_group", "seed": 42}).json()
    assert len(p["assignments"]) == 3
    assert not p["leakage_errors"]


def test_export_end_to_end_and_integrity(client):
    data = ready_project(client)
    job = export(client, data["pid"])
    assert job["status"] == "completed", job["error"]
    d = Path(job["dataset_dir"])
    assert (d / "manifest.json").is_file()
    assert (d / "det" / "train.txt").is_file() and (d / "det" / "val.txt").is_file()
    assert (d / "rec" / "character_dictionary.txt").is_file()

    # DET lines: official checker format (2 tab parts, JSON points+transcription)
    det_lines = []
    for split in ("train", "val", "test"):
        f = d / "det" / f"{split}.txt"
        if f.exists():
            det_lines += f.read_text(encoding="utf-8").splitlines()
    assert len(det_lines) == 2  # a.png + c.png (b.png incomplete)
    for line in det_lines:
        rel, label = line.split("\t")
        entries = json.loads(label)
        assert entries and all("points" in e and "transcription" in e
                               for e in entries)
        assert (d / "det" / rel).is_file()
    # a2 (reviewed, no transcription) exported with the placeholder, never empty
    a_line = next(l for l in det_lines if l.startswith("images/a.png"))
    entries = json.loads(a_line.split("\t")[1])
    assert any(e["transcription"] == "123" for e in entries)
    assert any(e["transcription"] == "text" for e in entries)  # placeholder
    # rejected / ignored never positive
    assert all(e["transcription"] not in ("BAD", "IGN")
               for l in det_lines for e in json.loads(l.split("\t")[1]))

    # REC: b1 crop from the INCOMPLETE drawing is allowed; unicode preserved
    rec_lines = []
    for split in ("train", "val", "test"):
        f = d / "rec" / f"{split}.txt"
        if f.exists():
            rec_lines += f.read_text(encoding="utf-8").splitlines()
    assert len(rec_lines) == 4  # a1, b1, b2 (incomplete drawing), c1
    assert any(l.endswith("\tØ600") for l in rec_lines)
    manifest = json.loads((d / "rec" / "crop_manifest.json").read_text(
        encoding="utf-8"))
    assert manifest["crops"] and manifest["failed"] == 0
    crop = manifest["crops"][0]
    for key in ("crop_id", "project_id", "image_id", "annotation_id", "polygon",
                "orientation", "dimensions", "original_transcription",
                "exported_transcription", "split", "crop_sha256"):
        assert key in crop

    report = None  # export report lives on the version row; fetched below
    versions = client.get("/api/datasets").json()
    ds = next(v for v in versions if v["versions"])
    rep = client.get(
        f"/api/datasets/{ds['id']}/versions/v1/export-report").json()
    assert rep["integrity"]["ok"], rep["integrity"]["failed_checks"]
    assert rep["paddlex_compatibility"]["status"] in ("passed", "pending")

    # original images unchanged (stored_path is not exposed by the API; read from DB)
    from backend.database.models import Image
    db = client.app.state.database.session()
    try:
        for img in (data["img1"], data["img2"], data["img3"]):
            row = db.get(Image, img["id"])
            stored = Path(row.stored_path)
            import hashlib
            assert hashlib.sha256(stored.read_bytes()).hexdigest() == img["sha256"]
    finally:
        db.close()


def test_export_det_only_needs_no_rec_artifacts(client):
    """Phase 06F item 1: DET-only export publishes without rec/ and without
    completed transcriptions (a2 is reviewed with an empty transcription)."""
    data = ready_project(client)
    job = export(client, data["pid"], version="v-det", types=["det"])
    assert job["status"] == "completed", job["error"]
    d = Path(job["dataset_dir"])
    assert (d / "det" / "train.txt").is_file()
    assert not (d / "rec").exists()
    assert (d / "reports" / "unsupported_characters.json").is_file()
    report = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert report["config"]["types"] == ["det"]
    assert report["counts"]["rec"] == {"crops": 0, "failed": 0, "crop_dims": []}
    # det lines still carry the placeholder for the untranscribed annotation
    det_lines = []
    for split in ("train", "val", "test"):
        f = d / "det" / f"{split}.txt"
        if f.exists():
            det_lines += f.read_text(encoding="utf-8").splitlines()
    assert det_lines
    a_line = next(l for l in det_lines if l.startswith("images/a.png"))
    entries = json.loads(a_line.split("\t")[1])
    assert any(e["transcription"] == "text" for e in entries)


def test_export_version_collision(client):
    data = ready_project(client)
    job = export(client, data["pid"], version="v1")
    assert job["status"] == "completed"
    r = client.post("/api/datasets/export",
                    json={"dataset_name": "DS", "version": "v1",
                          "project_ids": [data["pid"]]})
    assert r.status_code == 409


def test_snapshot_immutability_across_versions(client):
    data = ready_project(client)
    job1 = export(client, data["pid"], version="v1")
    d1 = Path(job1["dataset_dir"])
    # edit the live annotation AFTER v1 export
    client.post(f"/api/annotations/{data['c1']['annotation_id']}/review",
                json={"action": "set_transcription", "transcription": "ABC-2"})
    job2 = export(client, data["pid"], version="v2")
    assert job2["status"] == "completed"
    d2 = Path(job2["dataset_dir"])
    def rec_labels(d: Path) -> str:
        return "\n".join(
            (d / "rec" / f"{s}.txt").read_text(encoding="utf-8")
            for s in ("train", "val", "test")
            if (d / "rec" / f"{s}.txt").exists()
        )
    labels1 = rec_labels(d1)
    labels2 = rec_labels(d2)
    assert "ABC-1" in labels1 and "ABC-2" not in labels1
    assert "ABC-2" in labels2 and "ABC-1" not in labels2


def test_cancel_running_export_raises(client):
    settings = Settings(workspace=client.app.state.settings.workspace)
    # direct exporter call with immediate cancel
    from backend.database.session import Database
    db = Database(settings.db_path)
    session = db.session_factory()
    from backend.database.models import Dataset, DatasetJob
    ds = Dataset(name="C")
    session.add(ds)
    session.commit()
    job = DatasetJob(dataset_id=ds.id, version_label="v1", status="queued",
                     config=json.dumps({"project_ids": [ds.id],
                                        "types": ["det", "rec"]}),
                     snapshot=json.dumps({"frozen_at": "", "images": [],
                                          "annotations_by_image": {}}),
                     staging_dir=str(settings.workspace / "datasets" / ".staging" / "x"))
    session.add(job)
    session.commit()
    with pytest.raises(exporter.CancelledExport):
        exporter.run_export(settings, job, session, ds, "v1",
                            {"project_ids": [ds.id]}, lambda: True)
    session.close()


def test_dictionary_compatibility_flags_unsupported(client):
    data = ready_project(client)
    r = client.get(f"/api/datasets/dictionary/compatibility?project_id={data['pid']}")
    rep = r.json()
    assert rep["pretrained_size"] == len(TEST_CHARS)
    # add a char that is not in the synthetic dict to verify detection
    client.post(f"/api/annotations/{data['a1']['annotation_id']}/review",
                json={"action": "set_transcription", "transcription": "123㎡"})
    rep2 = client.get(
        f"/api/datasets/dictionary/compatibility?project_id={data['pid']}").json()
    assert "㎡" in rep2["unsupported_characters"]
    assert rep2["proposed_extension"][-1] == "㎡"


def test_dictionary_route_not_shadowed_by_dataset_id(client):
    """Phase 06F item 2: the static /api/datasets/dictionary route must resolve
    before the parameterised /api/datasets/{dataset_id} route."""
    r = client.get("/api/datasets/dictionary")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["size"] == len(TEST_CHARS)
    assert body["characters"] == TEST_CHARS


def test_overlap_pair_scan_scales_and_is_correct():
    """Regression: hundreds of annotations must not trigger an O(n²)
    full-mask IoU explosion (597 real annotations hung for minutes)."""
    from backend.datasets.validation import _overlapping_pairs

    sq = [[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0]]
    anns = [
        {"ann_code": "a1", "polygon": [list(p) for p in sq], "status": "proposed"},
        {"ann_code": "a2", "polygon": [list(p) for p in sq], "status": "proposed"},
        {"ann_code": "a3",
         "polygon": [[500.0, 500.0], [540.0, 500.0], [540.0, 530.0], [500.0, 530.0]],
         "status": "proposed"},
    ]
    pairs = _overlapping_pairs(anns)
    assert len(pairs) == 1  # a3 is far away → bbox filter skips it exactly
    assert pairs[0][0] == "a1" and pairs[0][1] == "a2" and pairs[0][2] == 1.0

    import random
    rng = random.Random(7)
    many = []
    for i in range(300):
        x, y = rng.uniform(0, 1900), rng.uniform(0, 1900)
        many.append({"ann_code": f"m{i}", "status": "proposed",
                     "polygon": [[x, y], [x + 20, y], [x + 20, y + 8], [x, y + 8]]})
    t0 = time.time()
    out = _overlapping_pairs(many)
    elapsed = time.time() - t0
    assert elapsed < 10.0, f"overlap scan too slow: {elapsed:.1f}s"
    for a, b, iou in out:
        assert iou > 0.5