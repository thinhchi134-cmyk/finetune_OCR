"""Image storage service: SHA256, dimensions, original-resolution preservation."""
from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB guard for very large drawings


class StorageError(Exception):
    pass


def sanitize_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^\w.\-()+ ]", "_", name, flags=re.UNICODE)
    return name or "image"


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_dimensions(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as im:
            return im.size
    except (UnidentifiedImageError, OSError) as exc:
        raise StorageError(f"Unreadable image: {path.name}") from exc


def validate_upload(filename: str, size: int) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise StorageError(
            f"Unsupported file type '{ext or filename}'. Allowed: PNG, JPG, JPEG."
        )
    if size > MAX_UPLOAD_BYTES:
        raise StorageError(f"File too large: {filename}")


def store_upload(
    images_dir: Path, filename: str, content: bytes, sha256: str
) -> tuple[Path, str]:
    """Store raw bytes unchanged (original resolution preserved).

    Reuses an existing file in the same project with identical SHA256.
    Returns (stored_path, stored_filename).
    """
    safe_name = sanitize_filename(filename)
    stored_name = f"{sha256[:12]}_{safe_name}"
    stored_path = images_dir / stored_name
    if not stored_path.exists():
        tmp_path = stored_path.with_suffix(stored_path.suffix + ".part")
        tmp_path.write_bytes(content)
        actual_sha = sha256_of_file(tmp_path)
        if actual_sha != sha256:
            tmp_path.unlink(missing_ok=True)
            raise StorageError(f"SHA256 mismatch while storing {filename}")
        tmp_path.replace(stored_path)
    return stored_path, stored_name


def save_upload_stream(images_dir: Path, filename: str, fileobj) -> tuple[Path, str, str, int, int]:
    """Save an uploaded file object. Returns (path, stored_name, sha256, width, height)."""
    content = fileobj.read()
    validate_upload(filename, len(content))
    sha256 = hashlib.sha256(content).hexdigest()
    path, stored_name = store_upload(images_dir, filename, content, sha256)
    width, height = image_dimensions(path)
    return path, stored_name, sha256, width, height