"""Dataset split strategies and leakage prevention (Phase 04 spec §8).

Strategies:
  A manual        — preserve explicit train/val/test assignments on images.
  B drawing_group — assign complete source drawings (images) atomically.
  C project_group — assign complete project groups atomically.

Splitting happens BEFORE crop generation or augmentation. The same source
split is preserved for DET and REC exports. An existing dataset version's
split is never changed silently.
"""
from __future__ import annotations

import random
from collections import Counter

SPLITS = ("train", "val", "test")


def _counts_for(n_groups: int, ratios: dict) -> dict:
    """Deterministic largest-remainder allocation of groups to partitions."""
    total = sum(ratios.values()) or 1.0
    raw = {s: n_groups * ratios.get(s, 0.0) / total for s in SPLITS}
    counts = {s: int(raw[s]) for s in SPLITS}
    remainder = n_groups - sum(counts.values())
    order = sorted(SPLITS, key=lambda s: (-(raw[s] - counts[s]), s))
    for s in order[:max(remainder, 0)]:
        counts[s] += 1
    return counts


def assign_splits(images: list[dict], strategy: str, ratios: dict, seed: int
                  ) -> dict:
    """Return a split plan: assignments, group counts, achieved ratios,
    warnings and leakage errors. ``images`` are frozen snapshot records."""
    warnings: list[dict] = []
    errors: list[dict] = []
    assignments: dict[str, str] = {}
    groups: list[list[str]] = []

    if strategy == "manual":
        # The image record stores "validation"; the PaddleOCR partition file
        # is val.txt. Map explicitly, never silently.
        alias = {"train": "train", "validation": "val", "val": "val", "test": "test"}
        for img in images:
            split = alias.get((img.get("split") or "unassigned").lower(), "unassigned")
            if split not in SPLITS:
                assignments[img["id"]] = "unassigned"
                warnings.append({
                    "reason": "split_unassigned",
                    "explanation": "Image has no valid manual split assignment; "
                                   "excluded from export until assigned",
                    "image_id": img["id"], "filename": img["filename"],
                })
            else:
                assignments[img["id"]] = split
        groups = [[img["id"]] for img in images]
    elif strategy == "drawing_group":
        # Each source drawing (image) is one atomic group.
        rng = random.Random(seed)
        order = [img["id"] for img in images]
        rng.shuffle(order)
        groups = [[gid] for gid in order]
        counts = _counts_for(len(groups), ratios)
        idx = 0
        for split in SPLITS:
            for _ in range(counts[split]):
                if idx < len(groups):
                    for gid in groups[idx]:
                        assignments[gid] = split
                    idx += 1
        while idx < len(groups):  # remainder beyond ratios (tiny datasets)
            for gid in groups[idx]:
                assignments[gid] = "train"
            idx += 1
    elif strategy == "project_group":
        by_project: dict[str, list[str]] = {}
        for img in images:
            by_project.setdefault(img["project_id"], []).append(img["id"])
        rng = random.Random(seed)
        proj_ids = sorted(by_project)
        rng.shuffle(proj_ids)
        groups = [by_project[p] for p in proj_ids]
        counts = _counts_for(len(groups), ratios)
        idx = 0
        for split in SPLITS:
            for _ in range(counts[split]):
                if idx < len(groups):
                    for gid in groups[idx]:
                        assignments[gid] = split
                    idx += 1
        while idx < len(groups):
            for gid in groups[idx]:
                assignments[gid] = "train"
            idx += 1
        if len(groups) < len(SPLITS):
            warnings.append({
                "reason": "project_groups_insufficient",
                "explanation": f"Only {len(groups)} project group(s) available for "
                               f"{len(SPLITS)} partitions; requested ratios cannot "
                               "be achieved and empty partitions are not fabricated",
                "group_count": len(groups),
            })
    else:
        raise ValueError(f"unknown split strategy: {strategy}")

    if strategy != "manual":
        achieved = Counter(assignments.values())
        n = len(images) or 1
        for split in SPLITS:
            want = ratios.get(split, 0.0)
            got = achieved.get(split, 0) / n
            if want > 0 and got == 0:
                warnings.append({
                    "reason": "ratio_not_achievable",
                    "explanation": f"Requested {split} ratio {want:.2f} yielded 0 "
                                   "groups under group constraints",
                    "split": split, "achieved": round(got, 3),
                })

    errors.extend(_leakage_checks(images, assignments, strategy))
    near_dupes = _near_duplicates(images)
    return {
        "strategy": strategy,
        "seed": seed,
        "ratios": ratios,
        "assignments": assignments,
        "group_counts": {
            split: sum(1 for v in assignments.values() if v == split)
            for split in SPLITS
        },
        "achieved_ratios": {
            split: round(sum(1 for v in assignments.values() if v == split)
                         / max(len(images), 1), 4)
            for split in SPLITS
        },
        "warnings": warnings,
        "leakage_errors": errors,
        "near_duplicate_pairs": near_dupes,
    }


def _leakage_checks(images: list[dict], assignments: dict[str, str],
                    strategy: str) -> list[dict]:
    errors: list[dict] = []
    by_split_images: dict[str, list[dict]] = {s: [] for s in SPLITS}
    by_split_projects: dict[str, set] = {s: set() for s in SPLITS}
    for img in images:
        split = assignments.get(img["id"], "unassigned")
        if split in by_split_images:
            by_split_images[split].append(img)
            by_split_projects[split].add(img["project_id"])
    # Identical source-image hashes across partitions.
    hash_splits: dict[str, set] = {}
    for img in images:
        split = assignments.get(img["id"], "unassigned")
        hash_splits.setdefault(img["sha256"], set()).add(split)
    for sha, splits in hash_splits.items():
        real = splits - {"unassigned"}
        if len(real) > 1:
            errors.append({
                "reason": "duplicate_image_hash_across_partitions",
                "explanation": "Identical source-image hash assigned to multiple "
                               "partitions",
                "sha256": sha, "splits": sorted(real),
            })
    # Source project leakage when project-group splitting is selected.
    if strategy == "project_group":
        for proj in {i["project_id"] for i in images}:
            splits = {assignments[i["id"]] for i in images
                      if i["project_id"] == proj and i["id"] in assignments}
            if len(splits - {"unassigned"}) > 1:
                errors.append({
                    "reason": "project_leakage_across_partitions",
                    "explanation": "One project's images span multiple partitions "
                                   "under project-group splitting",
                    "project_id": proj, "splits": sorted(splits),
                })
    return errors


def _dhash(img_path: str, size: int = 8) -> int | None:
    import cv2
    import numpy as np
    try:
        data = np.fromfile(img_path, dtype=np.uint8)
    except OSError:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size))
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def _near_duplicates(images: list[dict], threshold: int = 6) -> list[dict]:
    """Advisory only: lightweight perceptual hash (dHash) near-duplicates."""
    hashes: list[tuple[dict, int]] = []
    for img in images:
        h = _dhash(img["stored_path"])
        if h is not None:
            hashes.append((img, h))
    pairs: list[dict] = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            a, ha = hashes[i]
            b, hb = hashes[j]
            dist = bin(ha ^ hb).count("1")
            if dist <= threshold:
                pairs.append({
                    "image_ids": [a["id"], b["id"]],
                    "hamming_distance": dist,
                    "advisory": True,
                })
    return pairs