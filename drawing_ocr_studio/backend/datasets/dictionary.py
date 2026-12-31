"""Recognition character dictionary management (Phase 04 spec §12).

The pretrained PP-OCRv5_server_rec character dictionary is embedded in the
model's ``inference.yml`` under ``PostProcess.character_dict`` (verified
against ~/.paddlex/official_models/PP-OCRv5_server_rec/inference.yml on
2026-12-25). Dictionaries can also be imported from a PaddleOCR-style txt
file (one character per line).

Rules:
- The pretrained dictionary is never silently replaced.
- Unsupported characters are never silently removed.
- A proposed extended dictionary is append-only and clearly marked as
  requiring a compatible training initialization strategy in Phase 07.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from pathlib import Path

PRETRAINED_DICT_MARKER = "pretrained"

# Characters that cannot survive a line-based dictionary txt round-trip:
# str.splitlines() treats them as line boundaries, so writing one as a
# "character line" corrupts the file (verified 2026-12-31: a transcription
# containing U+000A produced phantom empty lines in the materialized dict).
UNREPRESENTABLE_IN_DICT = frozenset(
    "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")

# inference.yml stores the character list as 2-space-indented YAML items:
#   PostProcess:
#     name: CTCLabelDecode
#     character_dict:
#     - 　
#     - 1
# A line parser is used instead of a YAML dependency to keep the isolated
# backend venv free of new packages (verified layout, Phase 04).
_DICT_KEY_RE = re.compile(r"^character_dict:\s*$")
_DICT_ITEM_RE = re.compile(r"^  - (.*)$")


def load_pretrained_dictionary(model_root: str, rec_model: str) -> list[str]:
    """Read PostProcess.character_dict from <model_root>/<rec_model>/inference.yml."""
    yml = Path(model_root).expanduser() / rec_model / "inference.yml"
    if not yml.exists():
        raise FileNotFoundError(f"inference.yml not found: {yml}")
    chars: list[str] = []
    in_section = False
    in_dict = False
    for raw in yml.read_text(encoding="utf-8").splitlines():
        stripped = raw.rstrip()
        if not in_dict:
            if _DICT_KEY_RE.match(stripped.strip()) and in_section:
                in_dict = True
            elif stripped and not stripped.startswith(" "):
                in_section = stripped.rstrip(":") == "PostProcess"
            continue
        m = _DICT_ITEM_RE.match(raw)
        if not m:
            break
        val = m.group(1)
        # YAML-quoted scalars: digits and punctuation like '0' or '[' are
        # stored single-quoted in inference.yml (verified 2026-12-25).
        if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1].replace("''", "'")
        elif len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1].replace('""', '"')
        chars.append(val)
    if not chars:
        raise ValueError(f"no PostProcess.character_dict parsed from {yml}")
    return chars


def load_imported_dictionary(path: str) -> list[str]:
    """Import a PaddleOCR-style dictionary txt: one character per line."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines()
    return [ln for ln in (l.rstrip("\n") for l in lines) if ln != ""]


def dictionary_hash(chars: list[str]) -> str:
    """Stable hash of the dictionary (order + size sensitive)."""
    payload = "\n".join(chars).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_dictionary_path(workspace: Path, path: str) -> Path:
    """Resolve an imported dictionary path; it must live under
    ``workspace/dictionaries`` so the browser can never point validation or
    export at an arbitrary file on the server."""
    allowed = (Path(workspace) / "dictionaries").resolve()
    target = Path(path).resolve()
    if not str(target).startswith(str(allowed) + os.sep):
        raise ValueError(
            f"imported dictionary must live in the workspace dictionaries "
            f"directory ({allowed})"
        )
    return target


def write_extended_dictionary(out_path: Path, chars: list[str]) -> str:
    """Write a PaddleOCR-style dictionary txt (one char per line); returns hash."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return dictionary_hash(chars)


def character_frequencies(transcriptions: list[str]) -> Counter:
    freq: Counter = Counter()
    for t in transcriptions:
        freq.update(t)
    return freq


def unsupported_characters(transcriptions: list[str],
                           dictionary_chars: set[str]) -> dict[str, int]:
    out: Counter = Counter()
    for t in transcriptions:
        for ch in t:
            if ch not in dictionary_chars:
                out[ch] += 1
    return dict(out)


def compatibility_report(transcriptions: list[str], pretrained: list[str],
                         active: list[str] | None = None) -> dict:
    """Dictionary compatibility report for the Dataset Builder.

    ``proposed_extension`` is append-only (pretrained chars first, then the
    new characters sorted) and is ONLY a proposal: changing dictionary order
    or size may invalidate the pretrained recognition head, so any modification
    requires a compatible training initialization strategy in Phase 07.
    """
    active_chars = active if active is not None else pretrained
    active_set = set(active_chars)
    unsup = unsupported_characters(transcriptions, set(pretrained))
    total_chars = sum(len(t) for t in transcriptions)
    unsupported_count = sum(unsup.values())
    proposed = list(active_chars)
    for ch in sorted(unsup):
        if ch in UNREPRESENTABLE_IN_DICT:
            continue  # cannot be stored in a line-based dictionary txt
        if ch not in proposed:
            proposed.append(ch)
    return {
        "pretrained_size": len(pretrained),
        "pretrained_hash": dictionary_hash(pretrained),
        "active_size": len(active_chars),
        "active_hash": dictionary_hash(active_chars),
        "using_pretrained": active_chars == pretrained,
        "dataset_character_count": len({ch for t in transcriptions for ch in t}),
        "total_transcription_chars": total_chars,
        "unsupported_char_count": unsupported_count,
        "unsupported_characters": {
            ch: {"count": n, "codepoint": f"U+{ord(ch):04X}"}
            for ch, n in sorted(unsup.items())
        },
        "unrepresentable_characters": {
            ch: {"count": n, "codepoint": f"U+{ord(ch):04X}"}
            for ch, n in sorted(unsup.items())
            if ch in UNREPRESENTABLE_IN_DICT
        },
        "coverage_percent": (
            round(100.0 * (total_chars - unsupported_count) / total_chars, 3)
            if total_chars else 100.0
        ),
        "proposed_extension": proposed,
        "proposed_extension_is_append_only": True,
        "note": "Proposed extension is for manual review only; it is never applied "
                "automatically and requires a compatible training initialization "
                "strategy (Phase 07). Unrepresentable control characters (e.g. "
                "U+000A) are excluded from the extension and must be cleaned from "
                "the transcriptions instead.",
    }