"""Phase 05C — parser for official PaddleOCR training log lines.

Training runs in a subprocess and its raw log is kept verbatim in
``<run_dir>/train.log``. This module extracts STRUCTURED progress/eval data
from the well-known ``ppocr`` log format (verified against the 05B smoke
log) so the orchestrator can persist metrics without fabricating anything:
only values present in the log are reported.

Recognized line types (prefix ``[timestamp] ppocr INFO: `` stripped first):

* progress: ``epoch: [1/1], global_step: 1, lr: 0.0, loss: 2.99, ...,
  ips: 1.66 samples/s, eta: 0:00:02, max_mem_reserved: 3594 MB, ...``
* eval:     ``cur metric, precision: 0, recall: 0.0, hmean: 0, fps: 11.0``
* best:     ``best metric, hmean: 0, is_float16: False, precision: 0,
  recall: 0.0, fps: 11.0, best_epoch: 1``
* save:     ``save model in <absolute path>``
* error:    ``Traceback (most recent call last):`` and ``Error: ...`` lines

Rec runs (Phase 06 B2) log different metric keys — RecMetric reports
``acc``/``norm_edit_dis`` instead of precision/recall/hmean/fps:

* eval:     ``cur metric, acc: 0.5, norm_edit_dis: 0.9``
* best:     ``best metric, acc: 0.5, norm_edit_dis: 0.9, best_epoch: 3``

Those are parsed generically (any ``key: number`` pairs after the
``cur metric,`` / ``best metric,`` prefix); the fixed det patterns above
keep their exact historical shape.
"""
from __future__ import annotations

import re

_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s+\w+\s+(?:INFO|WARNING|ERROR|DEBUG):\s*")

# Between ``lr:`` and ``loss:`` other fields may appear: det has none, but rec
# lines carry ``acc/norm_edit_dis/CTCLoss/NRTRLoss`` (Phase 06 B2). The lazy
# pair loop absorbs them; the lookbehind keeps ``CTCLoss:`` from matching the
# bare ``loss:`` alternative.
_PROGRESS_RE = re.compile(
    r"epoch:\s*\[(?P<epoch>\d+)/(?P<total_epochs>\d+)\],\s*"
    r"global_step:\s*(?P<global_step>\d+),\s*"
    r"lr:\s*(?P<lr>[0-9.eE+-]+),\s*"
    r"(?:[A-Za-z_]\w*:\s*[^,]*,\s*)*?"
    r"(?<![A-Za-z_])loss:\s*(?P<loss>[0-9.eE+-]+)"
)
_IPS_RE = re.compile(r"ips:\s*([0-9.]+)\s*samples/s")
_ETA_RE = re.compile(r"eta:\s*(\S+?),")
_MEM_RE = re.compile(
    r"max_mem_reserved:\s*(\d+)\s*MB,\s*max_mem_allocated:\s*(\d+)\s*MB"
)

_EVAL_RE = re.compile(
    r"cur metric,\s*precision:\s*(?P<precision>[0-9.eE+-]+),\s*"
    r"recall:\s*(?P<recall>[0-9.eE+-]+),\s*"
    r"hmean:\s*(?P<hmean>[0-9.eE+-]+),\s*"
    r"fps:\s*(?P<fps>[0-9.eE+-]+)"
)
_BEST_RE = re.compile(
    r"best metric,\s*hmean:\s*(?P<hmean>[0-9.eE+-]+),\s*"
    r"is_float16:\s*(?P<is_float16>True|False),\s*"
    r"precision:\s*(?P<precision>[0-9.eE+-]+),\s*"
    r"recall:\s*(?P<recall>[0-9.eE+-]+),\s*"
    r"fps:\s*(?P<fps>[0-9.eE+-]+),\s*"
    r"best_epoch:\s*(?P<best_epoch>\d+)"
)
_SAVE_RE = re.compile(r"save model in\s+(?P<path>.+?)\s*$")

# Generic metric-pair parsing (rec: acc/norm_edit_dis; any future keys).
_METRIC_LINE_RE = re.compile(r"^(cur|best) metric,\s*(?P<pairs>.+)$")
_PAIR_RE = re.compile(r"([A-Za-z_]\w*):\s*([0-9.eE+-]+|True|False)")


def strip_prefix(line: str) -> str:
    return _PREFIX_RE.sub("", line)


def _parse_metric_pairs(text: str) -> dict:
    """Parse ``key: value`` pairs from a metric line; booleans stay bool,
    ``best_epoch`` becomes int, everything else float."""
    out: dict = {}
    for key, raw in _PAIR_RE.findall(text):
        if raw in ("True", "False"):
            out[key] = raw == "True"
        else:
            val = float(raw)
            out[key] = int(val) if key == "best_epoch" else val
    return out


def parse_line(line: str) -> dict | None:
    """Parse one raw log line; returns a typed dict or None.

    Types: ``progress`` | ``eval`` | ``best`` | ``save_model`` | ``error``.
    """
    text = strip_prefix(line.rstrip("\n"))
    if not text:
        return None

    if text.startswith("Traceback (most recent call last") or text.startswith(
        ("Error:", "Exception:", "ERROR:")
    ) or re.match(r"^[\w.]+(Error|Exception)\b", text):
        return {"type": "error", "message": text[:2000]}

    m = _BEST_RE.search(text)
    if m:
        d = m.groupdict()
        return {
            "type": "best",
            "hmean": float(d["hmean"]),
            "is_float16": d["is_float16"] == "True",
            "precision": float(d["precision"]),
            "recall": float(d["recall"]),
            "fps": float(d["fps"]),
            "best_epoch": int(d["best_epoch"]),
        }

    m = _EVAL_RE.search(text)
    if m:
        d = m.groupdict()
        return {
            "type": "eval",
            "precision": float(d["precision"]),
            "recall": float(d["recall"]),
            "hmean": float(d["hmean"]),
            "fps": float(d["fps"]),
        }

    # Generic metric lines (rec acc/norm_edit_dis, or any future keys).
    m = _METRIC_LINE_RE.search(text)
    if m:
        pairs = _parse_metric_pairs(m.group("pairs"))
        if pairs:
            ptype = "best" if m.group(1) == "best" else "eval"
            return {"type": ptype, **pairs}

    m = _PROGRESS_RE.search(text)
    if m:
        d = m.groupdict()
        out = {
            "type": "progress",
            "epoch": int(d["epoch"]),
            "total_epochs": int(d["total_epochs"]),
            "global_step": int(d["global_step"]),
            "lr": float(d["lr"]),
            "loss": float(d["loss"]),
        }
        m2 = _IPS_RE.search(text)
        if m2:
            out["ips"] = float(m2.group(1))
        m3 = _ETA_RE.search(text)
        if m3:
            out["eta"] = m3.group(1)
        m4 = _MEM_RE.search(text)
        if m4:
            out["max_mem_reserved_mib"] = int(m4.group(1))
            out["max_mem_allocated_mib"] = int(m4.group(2))
        return out

    m = _SAVE_RE.search(text)
    if m:
        return {"type": "save_model", "path": m.group("path")}

    return None


def parse_log_text(text: str) -> list[dict]:
    """Parse a whole log file (used by tests and post-run recovery)."""
    out = []
    for line in text.splitlines():
        parsed = parse_line(line)
        if parsed:
            out.append(parsed)
    return out