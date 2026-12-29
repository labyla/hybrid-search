"""Scan files within explicitly configured roots."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

from pathspec import GitIgnoreSpec

from .index_report import IndexFailure, format_error
from .io import read_utf8_text_replace


@dataclass(frozen=True)
class ScannedFile:
    """Metadata for a discovered markdown file."""

    path: Path
    mtime: float
    size: int
    ctime_ns: int
    inode: int

    def check_unchanged(self) -> None:
        current = self.path.lstat()
        if (current.st_ino, current.st_ctime_ns, current.st_size) != (self.inode, self.ctime_ns, self.size):
            raise OSError(f"Source changed during indexing: {self.path}")


@dataclass(frozen=True)
class ScanReport:
    files: tuple[ScannedFile, ...]
    cleanup_roots: tuple[Path, ...]
    failed_files: tuple[IndexFailure, ...]
    cleanup_skipped_roots: tuple[str, ...]
    directories: tuple[Path, ...] = ()


def source_in_scope(path: Path, roots: tuple[Path, ...], protected: tuple[Path, ...] = ()) -> bool:
    if not any(path.is_relative_to(root) for root in roots):
        return False
    if any(path.is_relative_to(directory) for directory in protected):
        return False
    parts = {part.lower() for part in path.parts}
    name = path.name.lower()
    return (
        not parts & {".git", ".hybridsearch", ".aws", ".ssh", ".gnupg", ".kube"}
        and not name.startswith((".env", "credentials.", "secret.", "secrets.", "service-account.", "client_secret"))
        and name not in {"credentials", "secrets", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
        and path.suffix.lower() not in {".pem", ".key", ".p12", ".pfx", ".kdbx", ".jks", ".keystore"}
    )


def scan_paths(
    paths: list[str | Path] | tuple[Path, ...],
    *,
    allowed_roots: tuple[Path, ...] | None = None,
    protected: tuple[Path, ...] = (),
    extensions: tuple[str, ...] = (".md", ".markdown"),
    ignore_hidden: bool = True,
    ignore_files: list[str] | tuple[str, ...] | None = None,
    include: tuple[str, ...] = (),
    exclude: list[str] | tuple[str, ...] | None = None,
) -> ScanReport:
    """Discover canonical files and record only fully checked directories for cleanup."""
    selected = [Path(p).expanduser().absolute() for p in paths]
    roots = (
        allowed_roots
        if allowed_roots is not None
        else tuple(p.resolve() if p.is_dir() else p.parent.resolve() for p in selected)
    )
    files: dict[Path, ScannedFile] = {}
    directories = set()
    failures: list[IndexFailure] = []
    cleanup_roots: list[Path] = []
    directory_roots: set[Path] = set(selected).intersection(roots)
    policy = IgnorePolicy(ignore_files=ignore_files, exclude=exclude)
    includes = GitIgnoreSpec.from_lines(include) if include else None
    matchers = {root: policy.matcher(root) for root in roots}

    def failed(path: Path, error: BaseException) -> None:
        failures.append(IndexFailure(str(path), format_error(error)))

    def permitted(path: Path, *, directory: bool = False) -> bool:
        if not source_in_scope(path, roots, protected):
            return False
        for root, matcher in matchers.items():
            if not path.is_relative_to(root):
                continue
            relative = path.relative_to(root)
            if ignore_hidden and any(part.startswith(".") for part in relative.parts):
                continue
            if policy.enabled and relative.parts:
                matcher.load_ancestors(path)
                if matcher.is_ignored(path, is_directory=directory):
                    continue
            if directory or includes is None or includes.match_file(relative.as_posix()):
                return True
        return False

    def add(path: Path) -> None:
        if not source_in_scope(path, roots, protected):
            return
        if ignore_hidden and not any(
            path.is_relative_to(root) and all(not part.startswith(".") for part in path.relative_to(root).parts)
            for root in roots
        ):
            return
        canonical = path.resolve(strict=True)
        if canonical.suffix.lower() not in extensions or not permitted(canonical):
            return
        stat = canonical.stat()
        if S_ISREG(stat.st_mode):
            files[canonical] = ScannedFile(canonical, stat.st_mtime, stat.st_size, stat.st_ctime_ns, stat.st_ino)

    def walk_error(exc: OSError) -> None:
        failed(Path(exc.filename or root), exc)

    for selected_path in selected:
        try:
            root = selected_path.resolve(strict=True)
            if not source_in_scope(root, roots, protected):
                raise ValueError("Path is outside the configured roots or protected by the file policy.")
            if not root.is_dir():
                add(selected_path)
                continue
            directory_roots.add(root)
            if selected_path.is_symlink() and selected_path not in roots:
                continue
            if not permitted(root, directory=True):
                continue
            previous_failures = len(failures)
            for dirpath, dirnames, filenames in os.walk(root, onerror=walk_error):
                directory = Path(dirpath)
                directories.add(directory)
                for name in tuple(dirnames):
                    child = directory / name
                    try:
                        if child.is_symlink() or not permitted(child, directory=True):
                            dirnames.remove(name)
                    except (OSError, ValueError, RuntimeError) as exc:
                        dirnames.remove(name)
                        failed(child, exc)
                for name in filenames:
                    candidate = directory / name
                    if candidate.suffix.lower() not in extensions:
                        continue
                    try:
                        if not source_in_scope(candidate, roots, protected):
                            continue
                        add(candidate)
                    except FileNotFoundError as exc:
                        if not candidate.is_symlink():
                            failed(candidate, exc)
                    except (OSError, ValueError, RuntimeError) as exc:
                        failed(candidate, exc)
            if len(failures) == previous_failures:
                cleanup_roots.append(root)
        except (OSError, ValueError, RuntimeError) as exc:
            failed(selected_path, exc)
    skipped = tuple(str(path) for path in sorted(directory_roots.difference(cleanup_roots)))
    return ScanReport(
        tuple(files[path] for path in sorted(files)),
        tuple(cleanup_roots),
        tuple(failures),
        skipped,
        tuple(sorted(directories)),
    )


class IgnorePolicy:
    """Gitignore-compatible rules applied independently to each index root."""

    def __init__(
        self,
        *,
        ignore_files: list[str] | tuple[str, ...] | None = None,
        exclude: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.ignore_files = _normalize_ignore_file_names(ignore_files or ())
        self.exclude = tuple(str(pattern) for pattern in (exclude or ()))
        self.enabled = bool(self.ignore_files or self.exclude)

    def matcher(self, root: Path) -> _RootIgnoreMatcher:
        """Create a matcher whose ignore discovery is bounded by *root*."""
        return _RootIgnoreMatcher(root.resolve(), self.ignore_files, self.exclude)


class _RootIgnoreMatcher:
    """Ignore matcher for one directory root."""

    def __init__(self, root: Path, ignore_files: tuple[str, ...], exclude: tuple[str, ...]) -> None:
        self.root = root
        self.ignore_files = ignore_files
        self._specs_by_directory: dict[Path, tuple[GitIgnoreSpec, ...]] = {}
        self._exclude_spec = GitIgnoreSpec.from_lines(exclude) if exclude else None

    def load_directory(self, directory: Path) -> None:
        """Load configured ignore files located directly in *directory*."""
        directory = directory.resolve()
        if directory in self._specs_by_directory:
            return
        try:
            directory.relative_to(self.root)
        except ValueError:
            return

        specs: list[GitIgnoreSpec] = []
        for name in self.ignore_files:
            ignore_path = directory / name
            if ignore_path.is_symlink() or not ignore_path.is_file():
                continue
            lines = read_utf8_text_replace(ignore_path).splitlines()
            specs.append(GitIgnoreSpec.from_lines(lines))
        self._specs_by_directory[directory] = tuple(specs)

    def load_ancestors(self, path: Path) -> None:
        """Load ignore files from the root through the path's parent."""
        path = path.resolve()
        try:
            relative_parent = path.parent.relative_to(self.root)
        except ValueError:
            return

        directory = self.root
        self.load_directory(directory)
        for part in relative_parent.parts:
            directory /= part
            self.load_directory(directory)

    def is_ignored(self, path: Path, *, is_directory: bool = False) -> bool:
        """Return whether *path* is excluded by the currently loaded rules."""
        path = path.resolve()
        try:
            root_relative = path.relative_to(self.root)
        except ValueError:
            return False

        ignored = False
        directory = self.root
        for part in path.parent.relative_to(self.root).parts:
            ignored = self._apply_directory_specs(directory, path, is_directory, ignored)
            directory /= part
        ignored = self._apply_directory_specs(directory, path, is_directory, ignored)

        if self._exclude_spec is not None:
            candidate = root_relative.as_posix()
            if is_directory:
                candidate += "/"
            result = self._exclude_spec.check_file(candidate)
            if result.include is not None:
                ignored = result.include
        return ignored

    def _apply_directory_specs(self, directory: Path, path: Path, is_directory: bool, ignored: bool) -> bool:
        for spec in self._specs_by_directory.get(directory, ()):
            candidate = path.relative_to(directory).as_posix()
            if is_directory:
                candidate += "/"
            result = spec.check_file(candidate)
            if result.include is not None:
                ignored = result.include
        return ignored


def _normalize_ignore_file_names(names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    normalized: list[str] = []
    for raw_name in names:
        name = str(raw_name).strip()
        if not name or name in {".", ".."} or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Ignore file must be a filename without directory components: {raw_name!r}")
        if name not in normalized:
            normalized.append(name)
    return tuple(normalized)
