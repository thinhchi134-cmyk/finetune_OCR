"""Phase 06A — evaluation dataset eligibility (spec §8, §9).

Only validated immutable dataset versions may be evaluated.  Every check is
reported with a machine-readable reason so the UI and the run manifest can
show exactly why an image/dataset was accepted or blocked.  Missing ground
truth is never treated as confirmed background: an image in the selected
partition without any ground-truth polygon blocks standard accuracy
evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .matching import is_simple, poly_area


def load_split_labels(version_dir: Path, partition: str) -> list[dict]:
    """Parse ``det/<partition>.txt`` (Phase 04 layout: path<TAB>json list)."""
    txt = version_dir / "det" / f"{partition}.txt"
    rows: list[dict] = []
    if not txt.is_file():
        return rows
    for line in txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "\t" not in line:
            continue
        img, _, payload = line.partition("\t")
        try:
            polys = json.loads(payload)
        except json.JSONDecodeError:
            polys = []
        rows.append({
            "image": img.replace("/", "\\").replace("\\", "/"),
            "polygons": [
                {
                    "transcription": p.get("transcription"),
                    "points": p.get("points") or [],
                    # Phase 04 omits ignored annotations by default; the only
                    # ignore token understood by DetLabelEncode is "*"/"###".
                    "ignore": str(p.get("transcription")) in ("*", "###"),
                }
                for p in polys
                if isinstance(p, dict)
            ],
        })
    return rows


def verify_checksums(version_dir: Path) -> dict:
    """Re-verify sha256 of every file listed in ``checksums.json``."""
    ck_path = version_dir / "checksums.json"
    out: dict[str, Any] = {"checked": 0, "missing": [], "mismatched": [], "status": "ok"}
    if not ck_path.is_file():
        out["status"] = "missing_checksums"
        return out
    data = json.loads(ck_path.read_text(encoding="utf-8"))
    items: list[tuple[str, str]] = []
    if isinstance(data, dict):
        items = [(k, v) for k, v in data.items() if isinstance(v, str)]
    elif isinstance(data, list):
        for e in data:
            if isinstance(e, dict) and e.get("path"):
                items.append((e["path"], e.get("sha256", "")))
    from ..training.environment import sha256_file
    for rel, expected in items:
        p = version_dir / rel
        if not p.is_file():
            out["missing"].append(rel)
            out["checked"] += 1
            continue
        actual = sha256_file(p)
        out["checked"] += 1
        if expected and actual != expected:
            out["mismatched"].append(rel)
    if out["missing"] or out["mismatched"]:
        out["status"] = "failed"
    return out


def split_isolation(version_dir: Path) -> dict:
    """Verify train/val/test image sets are pairwise disjoint (spec §8)."""
    man_path = version_dir / "split_manifest.json"
    out: dict[str, Any] = {"status": "ok", "overlaps": [], "counts": {}}
    if not man_path.is_file():
        out["status"] = "missing_split_manifest"
        return out
    man = json.loads(man_path.read_text(encoding="utf-8"))
    sets: dict[str, set] = {}
    if isinstance(man, dict):
        for key in ("train", "val", "test"):
            val = man.get(key) or []
            names = set()
            for e in val:
                if isinstance(e, str):
                    names.add(Path(e).name)
                elif isinstance(e, dict):
                    names.add(Path(str(e.get("image") or e.get("path") or e.get("filename") or "")).name)
            sets[key] = names
    out["counts"] = {k: len(v) for k, v in sets.items()}
    keys = [k for k in ("train", "val", "test") if sets.get(k)]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = sets[keys[i]] & sets[keys[j]]
            if inter:
                out["overlaps"].append(
                    {"a": keys[i], "b": keys[j], "images": sorted(inter)[:20]}
                )
    if out["overlaps"]:
        out["status"] = "failed"
    return out


def check_eligibility(version_row, partition: str, image_hashes: dict | None = None) -> dict:
    """Full eligibility report for one immutable dataset version + partition.

    ``version_row`` is a ``DatasetVersion`` ORM row.  Returns
    ``{ok, blocking_errors, warnings, information, images, counts}``.
    """
    version_dir = Path(version_row.dataset_dir)
    blocking: list[dict] = []
    warnings: list[dict] = []
    information: list[dict] = []

    # 1. validation report of the export must be clean
    try:
        vrep = json.loads(version_row.validation_report or "{}")
    except json.JSONDecodeError:
        vrep = {}
    if vrep.get("blocking_errors"):
        blocking.append({
            "reason": "export_validation_blocking_errors",
            "explanation": f"{len(vrep['blocking_errors'])} blocking error(s) recorded at export time",
        })
    if vrep.get("status") not in ("passed", "ok", None, ""):
        warnings.append({
            "reason": "export_validation_status",
            "explanation": f"validation_report.status={vrep.get('status')!r}",
        })

    # 2. on-disk integrity
    ck = verify_checksums(version_dir)
    if ck["status"] != "ok":
        blocking.append({
            "reason": "checksum_integrity",
            "explanation": f"missing={len(ck['missing'])} mismatched={len(ck['mismatched'])} of {ck['checked']}",
        })
    else:
        information.append({"reason": "checksum_integrity", "explanation": f"{ck['checked']} files verified"})

    # 3. partition availability + per-image geometry
    rows = load_split_labels(version_dir, partition)
    if not rows:
        blocking.append({
            "reason": "partition_empty",
            "explanation": f"det/{partition}.txt missing or empty",
        })
    det_dir = version_dir / "det"
    images_out: list[dict] = []
    gt_total = 0
    for row in rows:
        img_path = det_dir / Path(row["image"])
        entry: dict[str, Any] = {"image": row["image"], "n_polygons": len(row["polygons"])}
        if not img_path.is_file():
            blocking.append({"reason": "image_missing", "image": row["image"],
                             "explanation": str(img_path)})
            images_out.append(entry)
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        entry["width"], entry["height"] = w, h
        care = [p for p in row["polygons"] if not p["ignore"]]
        entry["n_ignore"] = len(row["polygons"]) - len(care)
        gt_total += len(care)
        bad = 0
        for p in care:
            pts = p["points"]
            if not is_simple(pts) or poly_area(pts) <= 0:
                bad += 1
                continue
            xs = [q[0] for q in pts]
            ys = [q[1] for q in pts]
            if min(xs) < -2 or min(ys) < -2 or max(xs) > w + 2 or max(ys) > h + 2:
                bad += 1
        entry["n_invalid_polygons"] = bad
        if bad:
            blocking.append({"reason": "invalid_ground_truth_polygon", "image": row["image"],
                             "explanation": f"{bad} polygon(s) invalid or out of bounds"})
        if not care:
            # spec §8: missing ground truth must not be interpreted as background
            blocking.append({"reason": "no_ground_truth", "image": row["image"],
                             "explanation": "image in evaluation partition has zero care polygons"})
        images_out.append(entry)

    # 4. split isolation
    iso = split_isolation(version_dir)
    if iso["status"] != "ok":
        blocking.append({"reason": "split_isolation", "explanation": str(iso)[:300]})

    # 5. ignore-region consistency (informational)
    try:
        cfg = json.loads(version_row.config or "{}")
    except json.JSONDecodeError:
        cfg = {}
    det_cfg = cfg.get("det") or {}
    if not det_cfg.get("export_ignored_regions"):
        information.append({
            "reason": "ignore_regions_not_exported",
            "explanation": "export omitted ignored annotations; all exported GT polygons are care",
        })

    ok = not blocking
    return {
        "ok": ok,
        "dataset_id": version_row.dataset_id,
        "version": version_row.version_label,
        "partition": partition,
        "blocking_errors": blocking,
        "warnings": warnings,
        "information": information,
        "counts": {
            "images": len(rows),
            "gt_polygons_care": gt_total,
            "invalid_polygons": sum(e.get("n_invalid_polygons", 0) for e in images_out),
        },
        "images": images_out,
        "integrity": {"checksums": ck, "split_isolation": iso},
    }