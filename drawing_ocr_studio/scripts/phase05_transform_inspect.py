"""Phase 05 §28 — training transform inspection CLI (diagnostic only).

Runs the ACTUAL official PaddleOCR training transforms (from the pinned
repo's det config) over real training samples and exports, per sample:

* original image;
* transformed image (denormalized, for visual check);
* transformed polygons (after DetLabelEncode → IaaAugment → EastRandomCropData);
* supervision maps (threshold_map / shrink_map + masks from
  MakeBorderMap / MakeShrinkMap — the DB teacher signals);
* effective text dimensions (min-area-rect short side per GT polygon);
* ignored (``*``/``###`` tags) and clipped/out-of-bounds region statistics.

Objective (spec §28): verify that small engineering text remains adequately
represented during training.  No frontend, no training, no data mutation —
read-only over the dataset, output goes to ``--out`` only.

Usage (global training python, from drawing_ocr_studio/):

    python scripts/phase05_transform_inspect.py \
        --dataset-version <workspace/datasets/.../versions/vX> --split train \
        --n 8 --out <diag_dir> [--seed 7]

    # or a single sample:
    python scripts/phase05_transform_inspect.py \
        --image <img.png> --labels '[{"transcription":"A1","points":[[x,y],...]}]' \
        --out <diag_dir>

    # or one line of a Phase-04 label file:
    python scripts/phase05_transform_inspect.py \
        --label-line-file <path with one 'images/x.png<TAB>[...]'> line> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

STUDIO = Path(__file__).resolve().parents[1]


def _default_repo() -> Path:
    return STUDIO.parent / "PaddleOCR"


def _default_config(repo: Path) -> Path:
    return repo / "configs" / "det" / "PP-OCRv5" / "PP-OCRv5_server_det.yml"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import paddle

        paddle.seed(seed)
    except Exception:  # pragma: no cover — paddle import may be unavailable
        pass


def _min_side(poly: np.ndarray) -> float:
    """Short side of the polygon's min-area rect (effective text height)."""
    import cv2

    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3:
        return 0.0
    _, (w, h), _ = cv2.minAreaRect(pts)
    return float(min(w, h))


def _save_map_png(path: Path, m: np.ndarray) -> None:
    import cv2

    arr = np.asarray(m, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    lo, hi = float(arr.min()), float(arr.max())
    norm = ((arr - lo) / (hi - lo) * 255.0) if hi > lo else np.zeros_like(arr)
    cv2.imwrite(str(path), norm.astype(np.uint8))


def _denormalize_image(img_chw: np.ndarray, mean, std) -> np.ndarray:
    """Undo NormalizeImage(scale=1/255, hwc) for visual export (BGR)."""
    arr = np.asarray(img_chw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
    mean_a = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_a = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
    img = arr * std_a * 255.0 + mean_a * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def _poly_stats(polys: np.ndarray, ignore_tags, w: int, h: int) -> dict:
    dims, clipped, ignored = [], 0, 0
    if ignore_tags is None:
        ignore_tags = np.zeros(len(polys), bool)
    for i in range(len(polys)):
        poly = np.asarray(polys[i], dtype=np.float32)
        if bool(ignore_tags[i]):
            ignored += 1
            continue
        xs, ys = poly[:, 0], poly[:, 1]
        if xs.min() < -1 or ys.min() < -1 or xs.max() > w + 1 or ys.max() > h + 1:
            clipped += 1
        dims.append(_min_side(poly))
    dims_sorted = sorted(dims)
    return {
        "n_gt": int(len(polys)),
        "n_ignored": ignored,
        "n_care": len(dims),
        "n_clipped_or_oob": clipped,
        "effective_min_side_px": [round(d, 1) for d in dims_sorted],
        "n_below_8px": sum(1 for d in dims if d < 8),
        "n_8_16px": sum(1 for d in dims if 8 <= d < 16),
        "n_16_32px": sum(1 for d in dims if 16 <= d < 32),
        "n_32_plus_px": sum(1 for d in dims if d >= 32),
    }


def run_sample(ops: list, named_ops: list, sample: dict, out_dir: Path,
               norm_params: dict) -> dict:
    """Run the official op chain over one sample; export diagnostics."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    data = dict(sample)
    data.setdefault("epoch", 0)
    report: dict = {"sample": sample.get("filename", ""), "steps": []}

    # original copy
    img_path = Path(sample["img_path"])
    orig = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if orig is not None:
        cv2.imwrite(str(out_dir / "original.png"), orig)
        report["original_size_hw"] = list(orig.shape[:2])

    snap_polys = None
    snap_ignore = None
    for (name, op) in zip([n for n, _ in named_ops], ops):
        try:
            out = op(data)
        except Exception as e:  # op-level failure is part of the diagnosis
            report["steps"].append({"op": name, "error": str(e)[:300]})
            continue
        if out is None:
            report["steps"].append({"op": name, "skipped": "returned None"})
            break
        if not isinstance(out, dict):
            # KeepKeys ends the official chain with a list (batch collate);
            # keep the previous dict as the final state.
            report["steps"].append(
                {"op": name, "note": f"returned {type(out).__name__} "
                                     "(official chain end)"})
            break
        data = out
        step: dict = {"op": name, "ok": True}
        if name == "EastRandomCropData" and "polys" in data:
            img = data.get("image")
            if img is not None:
                hh, ww = img.shape[:2]
                snap_polys = np.asarray(data["polys"], dtype=np.float32)
                snap_ignore = np.asarray(data.get("ignore_tags",
                                                  np.zeros(len(snap_polys), bool)))
                step["crop_size_hw"] = [int(hh), int(ww)]
        if (name == "MakeShrinkMap" and snap_polys is None
                and "polys" in data):
            img = data.get("image")
            if img is not None:
                hh, ww = img.shape[:2]
                snap_polys = np.asarray(data["polys"], dtype=np.float32)
                snap_ignore = np.asarray(data.get("ignore_tags",
                                                  np.zeros(len(snap_polys), bool)))
                step["size_hw"] = [int(hh), int(ww)]
        for key in ("threshold_map", "shrink_map"):
            if key in data:
                _save_map_png(out_dir / f"{key}.png", data[key])
                np.save(out_dir / f"{key}.npy", np.asarray(data[key]))
                step[key] = "saved"
        if "polys" in data and "ignore_tags" in data:
            step["n_polys"] = int(len(data["polys"]))
            step["n_ignored"] = int(np.asarray(data["ignore_tags"]).sum())
        report["steps"].append(step)

    # transformed image export (final normalized CHW → denormalized BGR)
    final_img = data.get("image") if isinstance(data, dict) else None
    if final_img is not None:
        vis = _denormalize_image(
            final_img, norm_params.get("mean", [0, 0, 0]),
            norm_params.get("std", [1, 1, 1]))
        cv2.imwrite(str(out_dir / "transformed.png"), vis)
        report["transformed_size_hw"] = list(vis.shape[:2])

    # transformed polygons + supervision statistics
    if snap_polys is not None:
        hh, ww = report.get("transformed_size_hw",
                            report.get("original_size_hw", [0, 0]))[:2]
        report["polys_stats"] = _poly_stats(snap_polys, snap_ignore, ww, hh)
        report["polys_transformed"] = [
            [[round(float(x), 1), round(float(y), 1)] for x, y in p]
            for p in snap_polys
        ]
    return report


def load_samples(args) -> list[dict]:
    if args.label_line_file:
        lines = [l for l in Path(args.label_line_file)
                 .read_text(encoding="utf-8").splitlines() if l.strip()]
        return [_line_to_sample(l, args.image_dir) for l in lines]
    if args.image and args.labels:
        labels = json.loads(Path(args.labels).read_text(encoding="utf-8")
                            if Path(args.labels).is_file() else args.labels)
        return [{
            "img_path": str(Path(args.image).resolve()),
            "label": json.dumps(labels),
            "image": Path(args.image).read_bytes(),
            "filename": str(args.image),
            "ext_data": {},
        }]
    if args.dataset_version:
        det = Path(args.dataset_version) / "det"
        split = args.split or "train"
        txt = det / f"{split}.txt"
        if not txt.is_file():
            raise SystemExit(f"label file not found: {txt}")
        out = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            # det.txt lines are "<version_root_relative_image_path>\t<gt_json>";
            # image paths (e.g. "images/x.png") resolve against the version
            # root, not the det/ subdir.
            out.append(_line_to_sample(line, Path(args.dataset_version)))
            if len(out) >= args.n:
                break
        return out
    raise SystemExit("provide --image+--labels, --label-line-file or --dataset-version")


def _line_to_sample(line: str, base: Path) -> dict:
    img, _, payload = line.partition("\t")
    img_path = (base / img).resolve()
    return {
        "img_path": str(img_path),
        "label": payload.strip(),
        "image": img_path.read_bytes() if img_path.is_file() else b"",
        "filename": str(img_path),
        "ext_data": {},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="", help="official det yml (default: repo base config)")
    ap.add_argument("--repo", default="", help="PaddleOCR repo path")
    ap.add_argument("--image", default="")
    ap.add_argument("--labels", default="", help="JSON file or inline JSON list of GT polygons")
    ap.add_argument("--label-line-file", default="")
    ap.add_argument("--image-dir", default="", help="base dir for --label-line-file")
    ap.add_argument("--dataset-version", default="")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=4, help="max samples from dataset")
    ap.add_argument("--out", required=True, help="diagnostic output directory")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    repo = Path(args.repo) if args.repo else _default_repo()
    cfg_path = Path(args.config) if args.config else _default_config(repo)
    if not cfg_path.is_file():
        raise SystemExit(f"config not found: {cfg_path}")
    sys.path.insert(0, str(repo))

    import yaml

    from ppocr.data.imaug import create_operators  # noqa: PLC0415

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    transforms = cfg["Train"]["dataset"]["transforms"]
    named_ops = []
    for t in transforms:
        for name, params in t.items():
            named_ops.append((name, params or {}))
    ops = create_operators(transforms)

    # NormalizeImage params for denormalizing the visual export
    norm_params = {}
    for name, params in named_ops:
        if name == "NormalizeImage":
            norm_params = params

    _seed_all(args.seed)
    samples = load_samples(args)

    # CopyPaste needs official ext_data: random other samples that already
    # went through the load ops (DecodeImage + DetLabelEncode) with 4-point
    # polygons. Single-sample CLI: derive ext_data from the sample itself.
    load_idx = None
    for i, (name, _p) in enumerate(named_ops):
        if name == "DetLabelEncode":
            load_idx = i
            break
    load_ops = ops[: load_idx + 1] if load_idx is not None else []
    for sample in samples:
        ext: list = []
        if load_ops:
            try:
                d = dict(sample)
                for lop in load_ops:
                    d = lop(d)
                    if d is None:
                        break
                if (isinstance(d, dict) and "polys" in d
                        and np.asarray(d["polys"]).ndim == 3
                        and np.asarray(d["polys"]).shape[1] == 4):
                    ext = [d]
            except Exception:
                ext = []
        sample["ext_data"] = ext

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    reports = []
    for i, sample in enumerate(samples):
        _seed_all(args.seed + i)  # deterministic per-sample augmentation
        rep = run_sample(ops, named_ops, sample, out_root / f"sample_{i:02d}",
                         norm_params)
        reports.append(rep)
        print(f"[{i}] {rep['sample']}: "
              f"{json.dumps(rep.get('polys_stats', {}), ensure_ascii=False)}")

    # aggregate: are small-text GTs still represented after transforms?
    all_stats = [r["polys_stats"] for r in reports if "polys_stats" in r]
    care = sum(s["n_care"] for s in all_stats)
    below8 = sum(s["n_below_8px"] for s in all_stats)
    ignored = sum(s["n_ignored"] for s in all_stats)
    clipped = sum(s["n_clipped_or_oob"] for s in all_stats)
    summary = {
        "config": str(cfg_path),
        "repo_commit": "",
        "seed": args.seed,
        "n_samples": len(reports),
        "n_care_gt_total": care,
        "n_ignored_total": ignored,
        "n_clipped_or_oob_total": clipped,
        "n_care_below_8px_total": below8,
        "small_text_represented": (care == 0) or (below8 < care),
        "note": "diagnostic only — official transforms, no training, no data mutation",
    }
    try:
        import subprocess

        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10)
        summary["repo_commit"] = head.stdout.strip()
    except Exception:
        pass
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_root / "reports.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())