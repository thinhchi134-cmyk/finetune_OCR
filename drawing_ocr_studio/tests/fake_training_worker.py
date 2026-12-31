"""Fake stand-in for the official PaddleOCR ``tools/train.py`` (tests only).

Emits the EXACT log format observed in the 05B smoke log (verified against
``_smoke_05b_batch*/train.log``) and creates checkpoint files with official
naming — without importing paddle. Behavior is selected via env var
``FAKE_TRAIN_MODE``:

* ``ok``   (default): train the configured epochs, emit progress/eval/best/
             save lines, write latest/best_accuracy/iter_epoch_N/best_model
             checkpoints, exit 0.
* ``fail``: same, then emit a traceback-style error and exit 1.
* ``slow``: sleep 300 s after the first epoch's progress lines (for stop
             tests; the orchestrator terminates the process).

Also writes ``<run_dir>/worker_info.json`` (parent of save_model_dir)
recording the config values it received, so tests can assert what the
orchestrator actually injected (pretrained_model, data paths, epochs).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import yaml


def main() -> None:
    args = sys.argv[1:]
    cfg_path = None
    if "-c" in args:
        cfg_path = args[args.index("-c") + 1]
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    g = cfg.get("Global", {})
    train_ds = cfg.get("Train", {}).get("dataset", {})

    save_dir = Path(g.get("save_model_dir") or "output")
    save_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(g.get("epoch_num") or 1)
    mode = os.environ.get("FAKE_TRAIN_MODE", "ok")

    run_dir = save_dir.parent
    (run_dir / "worker_info.json").write_text(
        json.dumps(
            {
                "pretrained_model": g.get("pretrained_model"),
                "checkpoints": g.get("checkpoints"),
                "epoch_num": epochs,
                "save_model_dir": str(save_dir),
                "data_dir": train_ds.get("data_dir"),
                "label_file_list": train_ds.get("label_file_list"),
                "distributed": g.get("distributed"),
                "argv": args,
                "python": sys.executable,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    def log(msg: str) -> None:
        print(f"[2026-12-30 10:00:00] ppocr INFO: {msg}", flush=True)

    step = 0
    for epoch in range(1, epochs + 1):
        for _ in range(2):
            step += 1
            log(
                f"epoch: [{epoch}/{epochs}], global_step: {step}, "
                f"lr: 0.001000, loss: {2.5 + 0.1 * step:.6f}, "
                f"avg_reader_cost: 0.00100 s, avg_batch_cost: 0.10000 s, "
                f"avg_samples: 2.0, ips: 12.5 samples/s, eta: 0:00:03, "
                f"max_mem_reserved: 3594 MB, max_mem_allocated: 2755 MB"
            )
        if mode == "slow":
            time.sleep(300)
        log(
            "cur metric, precision: 0.400000, recall: 0.450000, "
            "hmean: 0.420000, fps: 11.015119085448964"
        )
        log(
            f"best metric, hmean: 0.420000, is_float16: False, "
            f"precision: 0.400000, recall: 0.450000, "
            f"fps: 11.015119085448964, best_epoch: {epoch}"
        )
        log(f"save model in {save_dir}\\latest")
        (save_dir / "latest.pdparams").write_bytes(b"fake-latest-weights")
        (save_dir / "best_accuracy.pdparams").write_bytes(b"fake-best-weights")
        (save_dir / f"iter_epoch_{epoch}.pdparams").write_bytes(b"fake-iter-weights")
        (save_dir / "best_model").mkdir(exist_ok=True)
        (save_dir / "best_model" / "model.pdparams").write_bytes(b"fake-best-model")
        time.sleep(0.05)

    if mode == "fail":
        print(
            "[2026-12-30 10:00:01] ppocr ERROR: Traceback (most recent call last):",
            flush=True,
        )
        print("RuntimeError: fake worker failure", flush=True)
        sys.exit(1)

    log("train end")
    sys.exit(0)


if __name__ == "__main__":
    main()