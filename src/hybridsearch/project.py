"""Local index ownership, serialisation and publication."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path

from filelock import FileLock, Timeout

from .config import Settings

SCHEMA_VERSION = 1
_DATABASE_NAME = re.compile(r"index-[0-9a-f]{12}\.db")


class IndexUnavailableError(RuntimeError):
    """The index is absent, belongs to another project, or needs rebuilding."""


class IndexBusyError(RuntimeError):
    """Another operation currently owns the index lock."""


@dataclass(frozen=True)
class IndexMetadata:
    schema_version: int
    project_dir: str
    database: str
    indexing: dict
    model_id: str
    model_digest: str
    dimension: int


class ProjectIndex:
    """A project-owned directory with a single active Milvus Lite database."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.index_path
        self.current = self.path / "current.json"
        self.lock_path = self.path / ".lock"

    def has_state(self) -> bool:
        """Avoid creating a lock in empty storage, but respect a first build in progress."""
        for path in (self.current, self.lock_path):
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            return True
        return False

    @contextmanager
    def locked(self, *, write: bool = False) -> Iterator[None]:
        if write:
            self.path.mkdir(parents=True, exist_ok=True)
        elif not self.path.is_dir():
            raise IndexUnavailableError(f"Index does not exist at {self.path}. Run 'hybridsearch index'.")
        try:
            with FileLock(self.lock_path, timeout=0):
                yield
        except Timeout as exc:
            raise IndexBusyError(f"Index is busy: {self.path}. Retry when the other operation finishes.") from exc

    def load(self, *, require_database: bool = True) -> IndexMetadata | None:
        try:
            if self.current.is_symlink():
                raise ValueError("the index manifest must be a regular file")
            metadata = IndexMetadata(**json.loads(self.current.read_text(encoding="utf-8")))
            if metadata.schema_version != SCHEMA_VERSION:
                raise ValueError("different index schema")
            if metadata.project_dir != str(self.settings.project_dir):
                raise ValueError(f"index belongs to {metadata.project_dir}")
            if not isinstance(metadata.database, str) or not _DATABASE_NAME.fullmatch(metadata.database):
                raise ValueError("invalid active database name")
            if (
                type(metadata.dimension) is not int
                or metadata.dimension <= 0
                or not isinstance(metadata.indexing, dict)
            ):
                raise ValueError("invalid index metadata")
            database = self.path / metadata.database
            if database.is_symlink() or (require_database and not database.is_file()):
                raise ValueError("the active database file is missing or invalid")
        except FileNotFoundError:
            return None
        except (ValueError, TypeError) as exc:
            raise IndexUnavailableError(f"Cannot use index at {self.path}: {exc}.") from exc
        return metadata

    def require(self) -> IndexMetadata:
        metadata = self.load()
        if metadata is None:
            raise IndexUnavailableError(f"Index does not exist at {self.path}. Run 'hybridsearch index'.")
        return metadata

    def indexing_settings(self) -> dict:
        config = self.settings
        return {
            "roots": [str(path) for path in config.roots],
            **({"profile": config.profile} if config.profile != "bge-m3" else {}),
            "extensions": list(config.extensions),
            "include": list(config.include),
            "exclude": list(config.exclude),
            "ignore_files": list(config.ignore_files),
            "max_chunk_size": config.max_chunk_size,
            "overlap_lines": config.overlap_lines,
            **({"tree_sitter": True} if config.tree_sitter else {}),
            **({"python_ast": True} if config.python_ast else {}),
        }

    def new_metadata(self, model_digest: str, dimension: int) -> IndexMetadata:
        return IndexMetadata(
            SCHEMA_VERSION,
            str(self.settings.project_dir),
            f"index-{uuid.uuid4().hex[:12]}.db",
            self.indexing_settings(),
            self.settings.model_id,
            model_digest,
            dimension,
        )

    def publish(self, metadata: IndexMetadata) -> bool:
        with (self.path / metadata.database).open("rb") as database:
            os.fsync(database.fileno())
        return self._write_json(self.current, asdict(metadata))

    def source_file(self, metadata: IndexMetadata) -> Path:
        return (self.path / metadata.database).with_suffix(".sources.json")

    def source_hashes(self, metadata: IndexMetadata) -> dict[str, str]:
        path = self.source_file(metadata)
        if path.is_symlink():
            raise OSError("Source fingerprints must be a regular file.")
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}  # 0.1.3 records only chunk IDs in Milvus.
        except ValueError as exc:
            raise OSError("Invalid source fingerprints.") from exc
        if not isinstance(values, dict) or not all(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) for value in values.values()
        ):
            raise OSError("Invalid source fingerprints.")
        return values

    def save_sources(self, metadata: IndexMetadata, hashes: dict[str, str]) -> None:
        self._write_json(self.source_file(metadata), hashes)

    def _write_json(self, target: Path, data: dict) -> bool:
        fd, scratch = tempfile.mkstemp(prefix=".current-", dir=self.path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(scratch, target)
        finally:
            Path(scratch).unlink(missing_ok=True)
        return self.sync_directory()

    def sync_directory(self) -> bool:
        # Keep the old database if durability of the pointer change could not be established.
        with suppress(OSError):
            fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            return True
        return False

    def discard(self, metadata: IndexMetadata) -> None:
        # A failed cleanup leaves an unreferenced derived file; it cannot change the active index.
        with suppress(OSError):
            (self.path / metadata.database).unlink(missing_ok=True)
            self.source_file(metadata).unlink(missing_ok=True)
