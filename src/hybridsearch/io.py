"""Text file helpers."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from stat import S_ISREG

logger = logging.getLogger(__name__)


class BinarySourceError(ValueError):
    """The selected file is not a supported UTF-8 text source."""


def read_utf8_text_replace(path: str | Path) -> str:
    """Read a canonical local path without following replacement symlinks."""
    return read_source(path)[0]


def read_source(path: str | Path) -> tuple[str, str]:
    """Decode and fingerprint the same bytes from one protected read."""
    p = Path(path).absolute()
    directory = os.open(p.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in p.parts[1:-1]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        file = os.open(p.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(file, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not S_ISREG(before.st_mode):
                raise BinarySourceError(f"Not a regular text file: {p}")
            data = stream.read()
            if os.fstat(stream.fileno()).st_ctime_ns != before.st_ctime_ns:
                raise OSError(f"Source changed while reading: {p}")
    finally:
        os.close(directory)
    if b"\0" in data or any(data.startswith(header) for header in (b"%PDF-", b"PK\x03\x04", b"\x7fELF")):
        raise BinarySourceError(f"Binary file: {p}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        text = data.decode("utf-8", errors="replace")
        if text.count("\ufffd") > max(1, len(text) // 20):
            raise BinarySourceError(f"File is not UTF-8 text: {p}") from e
        logger.warning(
            "File %s contains invalid UTF-8 at byte %d; replacing invalid bytes",
            p,
            e.start,
        )
    return text, hashlib.sha256(data).hexdigest()
