"""Upload validation: extension, real file format, size, emptiness, hash."""
from __future__ import annotations

import hashlib
import io
import os
import re
import zipfile
from dataclasses import dataclass

from fastapi import UploadFile

from ..errors import BadRequest, PayloadTooLarge, UnsupportedMedia

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ValidatedUpload:
    display_name: str
    extension: str  # includes dot, lower-case
    data: bytes
    sha256: str


def sanitize_filename(name: str | None) -> str:
    """Return a safe *display* name (never used as a storage path)."""
    base = os.path.basename((name or "").replace("\\", "/"))
    base = _CONTROL.sub("", base).strip()
    return base[:200] or "unnamed"


async def read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks, aborting as soon as the size limit is exceeded."""
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise PayloadTooLarge(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    return bytes(buf)


def validate_upload(filename: str | None, data: bytes, allowed: tuple[str, ...]) -> ValidatedUpload:
    """Validate type/format/emptiness and compute the SHA-256 hash.

    Raises:
        UnsupportedMedia: extension not allowed or content does not match it.
        BadRequest: empty or structurally corrupt file.
    """
    display = sanitize_filename(filename)
    ext = os.path.splitext(display)[1].lower()
    if ext not in allowed:
        raise UnsupportedMedia(f"Unsupported file type '{ext or 'unknown'}'. Allowed: {', '.join(allowed)}.")
    if not data:
        raise BadRequest("The uploaded file is empty.")

    if ext == ".pdf" and not data.lstrip()[:5] == b"%PDF-":
        raise UnsupportedMedia("File content is not a valid PDF (extension/content mismatch).")
    if ext == ".docx":
        if not data.startswith(b"PK"):
            raise UnsupportedMedia("File content is not a valid DOCX (extension/content mismatch).")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise BadRequest("The DOCX file is corrupt or has no document body.")
        except zipfile.BadZipFile as exc:
            raise BadRequest("The DOCX file is corrupt and cannot be read.") from exc
    if ext in (".txt", ".md") and b"\x00" in data[:4096]:
        raise UnsupportedMedia("File appears to be binary, not text.")

    return ValidatedUpload(display, ext, data, hashlib.sha256(data).hexdigest())
