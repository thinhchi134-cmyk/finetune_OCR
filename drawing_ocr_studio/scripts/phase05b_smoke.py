"""Phase 05B smoke test - validate the official PaddleOCR v3.8.0
PP-OCRv5_server_det training stack end-to-end on a synthetic TEST-ONLY
dataset before any real fine-tuning.

Exercised stages (spec 05B): dataloader -> forward -> backward -> optimizer
update -> checkpoint save -> checkpoint round-trip (reload into a freshly
built model + forward pass), all through the official implementation
(tools/train.py from the pinned repo clone).

Guarantees:
  * never touches the production workspace database or original drawings;
  * all artifacts live under workspace/training_runs/_smoke_05b_batch<N>/;
  * the base config is preserved (copied next to the generated run config);
  * smoke-complete does NOT mean real fine-tuning (synthetic data only).

Usage (global py312 - the approved training environment):
  python scripts/phase05b_smoke.py --batch-size 1
  python scripts/phase05b_smoke.py --batch-size 2 --epochs 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(r"C:/Users/thinh.nq/OneDrive - ACONS/Documents/yolo/finetune_OCR/PaddleOCR")
BASE_CONFIG = REPO / "configs" / "det" / "PP-OCRv5" / "PP-OCRv5_server_det.yml"
STUDIO = Path(r"C:/Users/thinh.nq/OneDrive - ACONS/Documents/yolo/finetune_OCR/drawing_ocr_studio")
BASE_MODELS = STUDIO / "workspace" / "training_runs" / "_base_models"
CKPT = BASE_MODELS / "PP-OCRv5_server_det_pretrained.pdparams"
CKPT_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
    "PP-OCRv5_server_det_pretrained.pdparams"
)
CKPT_SOURCE_DOC = "PaddleOCR docs/version3.x/model_list.md line 58 (tag v3.8.0)"
DATASET_SEED = 20261230


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return r.stdout.strip()


def provenance() -> dict:
    return {
        "repo_url": git("remote", "get-url", "origin"),
        "commit": git("rev-parse", "HEAD"),
        "tag": git("describe", "--tags", "--always"),
        "base_config": str(BASE_CONFIG),
        "base_config_sha256": sha256(BASE_CONFIG),
        "checkpoint": {
            "path": str(CKPT),
            "url": CKPT_URL,
            "source_doc": CKPT_SOURCE_DOC,
            "size_bytes": CKPT.stat().st_size,
            "sha256": sha256(CKPT),
        },
        "train_entry": str(REPO / "tools" / "train.py"),
        "created_utc": now(),
    }


def env_info() -> dict:
    code = (
        "import sys, json\n"
        "d = {'python': sys.version.split()[0]}\n"
        "import numpy, cv2\n"
        "d['numpy'] = numpy.__version__; d['cv2'] = cv2.__version__\n"
        "import paddle\n"
        "d['paddle'] = paddle.__version__\n"
        "d['paddle_cuda'] = paddle.version.cuda()\n"
        "d['paddle_cudnn'] = paddle.version.cudnn()\n"
        "import albumentations\n"
        "d['albumentations'] = albumentations.__version__\n"
        "import lmdb, rapidfuzz\n"
        "d['lmdb'] = getattr(lmdb, '__version__', 'unknown')\n"
        "d['rapidfuzz'] = rapidfuzz.__version__\n"
        "print(json.dumps(d))\n"
    )
    r = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if r.returncode != 0:
        return {"error": r.stderr.strip()[-2000:], "python": sys.version.split()[0]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def gpu_query() -> dict | None:
    r = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return None
    name, total, used, free, util = [x.strip() for x in r.stdout.split(",")]
    return {
        "gpu": name,
        "mem_total_mib": int(total),
        "mem_used_mib": int(used),
        "mem_free_mib": int(free),
        "util_pct": int(util),
    }


class GpuSampler:
    def __init__(self, path: Path, interval: float = 2.0):
        self.path = path
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("timestamp_utc,mem_used_mib,mem_free_mib,util_pct\n")
            while not self._stop.is_set():
                q = gpu_query()
                if q:
                    f.write(
                        f"{now()},{q['mem_used_mib']},{q['mem_free_mib']},{q['util_pct']}\n"
                    )
                    f.flush()
                self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def peak(self) -> dict | None:
        if not self.path.exists():
            return None
        rows = [ln.split(",") for ln in self.path.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
        if not rows:
            return None
        return {
            "max_mem_used_mib": max(int(r[1]) for r in rows),
            "min_mem_free_mib": min(int(r[2]) for r in rows),
            "max_util_pct": max(int(r[3]) for r in rows),
            "samples": len(rows),
        }


def make_dataset(smoke_dir: Path, n_train: int = 6, n_eval: int = 2) -> dict:
    """Synthetic TEST-ONLY detection dataset in official icdar-style format.

    Label line: <image path relative to data_dir>\\t<JSON list of
    {"points": [[x,y],...], "transcription": str}> (DetLabelEncode format).
    """
    data = smoke_dir / "data"
    imgs = data / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(DATASET_SEED)
    lines_train: list[str] = []
    lines_eval: list[str] = []
    n_boxes = 0
    sizes: list[list[int]] = []
    for i in range(n_train + n_eval):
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
        name = f"images/syn_{i:03d}.png"
        cv2.imwrite(str(imgs / f"syn_{i:03d}.png"), img)
        line = f"{name}\t{json.dumps(entries, ensure_ascii=False)}"
        (lines_train if i < n_train else lines_eval).append(line)
    (data / "train_label.txt").write_text("\n".join(lines_train) + "\n", encoding="utf-8")
    (data / "eval_label.txt").write_text("\n".join(lines_eval) + "\n", encoding="utf-8")
    return {
        "data_dir": str(data),
        "n_train": n_train,
        "n_eval": n_eval,
        "n_boxes": n_boxes,
        "image_sizes_wh": sizes,
        "seed": DATASET_SEED,
        "note": "synthetic TEST-ONLY data; not engineering drawings",
    }


def gen_config(smoke_dir: Path, batch_size: int, epochs: int) -> tuple[Path, dict]:
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    data = smoke_dir / "data"
    out = smoke_dir / "output"
    overrides: dict = {}

    def setp(path: list, value) -> None:
        node = cfg
        for k in path[:-1]:
            node = node[k]
        old = node.get(path[-1])
        node[path[-1]] = value
        overrides[".".join(map(str, path))] = {"old": old, "new": value}

    setp(["Global", "epoch_num"], epochs)
    setp(["Global", "save_epoch_step"], 1)
    setp(["Global", "eval_batch_step"], [0, 2])
    setp(["Global", "print_batch_step"], 1)
    setp(["Global", "save_model_dir"], str(out))
    setp(["Global", "save_res_path"], str(smoke_dir / "predicts.txt"))
    setp(["Global", "pretrained_model"], str(CKPT))
    setp(["Global", "distributed"], False)

    # total_epoch values come from the YAML anchor (&epoch_num) resolved at
    # load time; keep them consistent with the overridden epoch_num.
    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "total_epoch":
                    node[k] = epochs
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(cfg)

    setp(["Train", "dataset", "data_dir"], str(data))
    setp(["Train", "dataset", "label_file_list"], [str(data / "train_label.txt")])
    setp(["Train", "loader", "batch_size_per_card"], batch_size)
    setp(["Train", "loader", "num_workers"], 0)
    setp(["Eval", "dataset", "data_dir"], str(data))
    setp(["Eval", "dataset", "label_file_list"], [str(data / "eval_label.txt")])

    run_cfg = smoke_dir / "config_run.yml"
    run_cfg.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    shutil.copy2(BASE_CONFIG, smoke_dir / "config_base.yml")
    (smoke_dir / "overrides.json").write_text(
        json.dumps(overrides, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return run_cfg, overrides


def run_train(smoke_dir: Path, timeout: int) -> dict:
    log_path = smoke_dir / "train.log"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.run(
                [sys.executable, str(REPO / "tools" / "train.py"), "-c", str(smoke_dir / "config_run.yml")],
                cwd=REPO,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=timeout,
            )
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        exit_code = None
    duration = round(time.time() - t0, 1)
    tail: list[str] = []
    if log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
    return {"exit_code": exit_code, "duration_s": duration, "log": str(log_path), "log_tail": tail}


def find_checkpoints(out_dir: Path) -> list[dict]:
    if not out_dir.exists():
        return []
    cks = []
    for p in sorted(out_dir.rglob("*.pdparams")):
        cks.append(
            {"path": str(p), "size_bytes": p.stat().st_size, "mtime": p.stat().st_mtime}
        )
    return cks


def roundtrip(smoke_dir: Path) -> dict:
    """Reload a saved checkpoint into a freshly built model and run forward."""
    cks = find_checkpoints(smoke_dir / "output")
    if not cks:
        return {"ok": False, "reason": "no *.pdparams checkpoint found under output/"}
    best = [c for c in cks if "best" in str(c["path"]).lower()]
    pick = best[-1] if best else max(cks, key=lambda c: c["mtime"])
    sys.path.insert(0, str(REPO))
    import paddle
    from ppocr.modeling.architectures import build_model

    cfg = yaml.safe_load((smoke_dir / "config_run.yml").read_text(encoding="utf-8"))
    model = build_model(cfg["Architecture"])
    state = paddle.load(pick["path"])
    msd = model.state_dict()
    missing = [k for k in msd if k not in state]
    extra = [k for k in state if k not in msd]
    for k in list(msd):
        if k in state:
            msd[k] = state[k]
    model.set_state_dict(msd)
    model.eval()
    x = paddle.randn([1, 3, 640, 640])
    with paddle.no_grad():
        outs = model(x)

    def desc(o):
        if isinstance(o, dict):
            return {
                k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__)
                for k, v in o.items()
            }
        if hasattr(o, "shape"):
            return list(o.shape)
        return type(o).__name__

    seq = outs if isinstance(outs, (list, tuple)) else [outs]
    return {
        "ok": True,
        "checkpoint": pick,
        "paddle": paddle.__version__,
        "n_model_keys": len(msd),
        "n_ckpt_keys": len(state),
        "n_missing": len(missing),
        "missing_keys_sample": missing[:10],
        "n_extra": len(extra),
        "extra_keys_sample": extra[:10],
        "forward_outputs": [desc(o) for o in seq],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--smoke-root", default=str(STUDIO / "workspace" / "training_runs"))
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()

    smoke_dir = Path(args.smoke_root) / f"_smoke_05b_batch{args.batch_size}"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "stage": "05B",
        "spec_note": "smoke-complete != real fine-tuning; synthetic TEST-ONLY data",
        "started_utc": now(),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "smoke_dir": str(smoke_dir),
    }

    report["provenance"] = provenance()
    report["environment"] = env_info()
    report["gpu_preflight"] = gpu_query()
    report["dataset"] = make_dataset(smoke_dir)
    run_cfg, overrides = gen_config(smoke_dir, args.batch_size, args.epochs)
    report["config"] = {
        "run_config": str(run_cfg),
        "base_config": str(BASE_CONFIG),
        "n_overrides": len(overrides),
        "overrides_file": str(smoke_dir / "overrides.json"),
    }

    if args.skip_train:
        report["train"] = {"skipped": True}
        report["gpu_peak"] = None
    else:
        sampler = GpuSampler(smoke_dir / "gpu_samples.csv")
        sampler.start()
        try:
            report["train"] = run_train(smoke_dir, args.timeout)
        finally:
            sampler.stop()
        report["gpu_peak"] = sampler.peak()
    report["checkpoints"] = find_checkpoints(smoke_dir / "output")

    try:
        report["roundtrip"] = roundtrip(smoke_dir)
    except Exception as e:  # noqa: BLE001 - report, never crash the harness
        import traceback

        report["roundtrip"] = {
            "ok": False,
            "reason": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-3000:],
        }

    train = report.get("train", {})
    rt = report["roundtrip"]
    problems = []
    if not train.get("skipped") and train.get("exit_code") != 0:
        problems.append(f"train exit_code={train.get('exit_code')}")
    if not report["checkpoints"]:
        problems.append("no checkpoint produced")
    if not rt.get("ok"):
        problems.append(f"roundtrip failed: {rt.get('reason')}")
    elif rt.get("n_missing", 1) > 0:
        problems.append(f"checkpoint missing {rt['n_missing']} model keys")
    verdict = "PASS" if not problems else ("WARN" if rt.get("ok") else "FAIL")
    report["problems"] = problems
    report["verdict"] = verdict
    report["finished_utc"] = now()

    (smoke_dir / "smoke_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"verdict={verdict} smoke_dir={smoke_dir}")
    for p in problems:
        print(f"  problem: {p}")
    if rt.get("ok"):
        print(
            f"  roundtrip: ckpt_keys={rt['n_ckpt_keys']} model_keys={rt['n_model_keys']} "
            f"missing={rt['n_missing']} extra={rt['n_extra']}"
        )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())