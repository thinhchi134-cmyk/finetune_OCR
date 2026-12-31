"""Phase 05 — PP-OCRv5_server_det fine-tuning support (Studio).

Modules:
  environment   05A training environment report (probes via subprocesses)
  base_models   05A base model reference & integrity verification
  config_gen    05A run-specific training config generator (whitelisted
                overrides, base config preserved)
  runs          05A training run directory scaffold

Training itself is orchestrated in 05C through the pinned official PaddleOCR
repo clone (tools/train.py); nothing in this package imports paddle.
"""