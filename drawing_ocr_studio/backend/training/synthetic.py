"""Phase 05C — synthetic TEST-ONLY detection dataset generator.

Mirrors the validated 05B smoke generator (``scripts/phase05b_smoke.py``)
but writes the OFFICIAL split layout used by the exported datasets and by
the training configs:

    <root>/images/syn_XXX.png
    <root>/train.txt | val.txt | test.txt

Label line format (DetLabelEncode / SimpleDataSet):
``images/<name>.png<TAB>[{"points": [[x,y],...], "transcription": str}, ...]``
with paths relative to ``root``.

SYNTHETIC DATA IS TEST-ONLY: rectangles + lines on white canvas, nothing to
do with engineering drawings. Runs generated from this module must stay
``kind="smoke"`` / ``test_only=True`` and are never production candidates.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DATASET_SEED = 20261230


def generate_synthetic_dataset(
    root: Path,
    n_train: int = 6,
    n_val: int = 2,
    n_test: int = 0,
    seed: int = DATASET_SEED,
) -> dict:
    """Generate the synthetic dataset under ``root``; returns an info dict."""
    root = Path(root)
    imgs = root / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lines: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}
    n_boxes = 0
    sizes: list[list[int]] = []
    total = n_train + n_val + n_test
    for i in range(total):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"
        w = int(rng.integers(800, 1000))
        h = int(rng.integers(640, 760))
        sizes.append([w, h])
        img = np.full((h, w, 3), 255, np.uint8)
        entries = []
        for b in range(int(rng.integers(3, 6))):
            x1 = int(rng.integers(30, max(31, w - 360)))
            y1 = int(rng.integers(30, max(31, h - 200)))
            x2 = min(x1 + int(rng.integers(120, 320)), w - 15)
            y2 = min(y1 + int(rng.integers(50, 150)), h - 15)
            cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
            cv2.line(img, (x1 + 8, (y1 + y2) // 2), (x2 - 8, (y1 + y2) // 2), (20, 20, 20), 3)
            entries.append(
                {
                    "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    "transcription": f"SMOKE{i:03d}B{b}",
                }
            )
        n_boxes += len(entries)
        counts[split] += 1
        name = f"images/syn_{i:03d}.png"
        cv2.imwrite(str(imgs / f"syn_{i:03d}.png"), img)
        lines[split].append(f"{name}\t{json.dumps(entries, ensure_ascii=False)}")

    for split in ("train", "val", "test"):
        p = root / f"{split}.txt"
        content = "\n".join(lines[split])
        p.write_text(content + ("\n" if content else ""), encoding="utf-8")

    return {
        "data_dir": str(root),
        "counts": counts,
        "n_boxes": n_boxes,
        "image_sizes_wh": sizes,
        "seed": seed,
        "test_only": True,
        "note": "synthetic TEST-ONLY data; not engineering drawings",
    }