"""HybridSearch indexing and retrieval."""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .chunker import (
    MARKDOWN_EXTENSIONS,
    Chunk,
    chunk_markdown,
    chunk_text,
    clean_content_for_embedding,
    compute_chunk_id,
    section_bounds,
)
from .config import settings_for
from .embeddings import OnnxEmbedding
from .index_report import IndexFailure, IndexReport, format_error
from .io import BinarySourceError, read_utf8_text_replace
from .project import IndexBusyError, IndexMetadata, IndexUnavailableError, ProjectIndex
from .scanner import scan_paths, source_in_scope
from .store import CollectionNotFoundError, MilvusStore, SearchHit

SearchMode = Literal["hybrid", "dense", "bm25"]


@dataclass(frozen=True)
class ExpandedText:
    chunk_hash: str
    source: str
    heading: str
    start_line: int
    end_line: int
    content: str


@dataclass(frozen=True)
class IndexStats:
    index_path: str
    schema_version: int
    model_id: str
    dimension: int
    indexed_chunks: int
    indexed_sources: int


class HybridSearch:
    """Index and search files in an isolated local project."""

    def __init__(
        self,
        project_dir: str | Path | None = None,
        *,
        index_path: str | Path | None = None,
        model_dir: str | Path | None = None,
        roots: Sequence[str | Path] | None = None,
    ) -> None:
        self.settings = settings_for(
            project_dir,
            index_path=index_path,
            model_dir=model_dir,
            roots=tuple(roots) if roots is not None else None,
        )
        self._index = ProjectIndex(self.settings)
        self._embedder: OnnxEmbedding | None = None
        self._asset_stats: tuple | None = None
        self._model_digest = ""

    def _model(self) -> tuple[OnnxEmbedding, str]:
        cfg = self.settings
        directory = cfg.model_dir
        if directory is None:
            raise FileNotFoundError(
                "Set embedding.model_dir or HYBRIDSEARCH_MODEL_DIR to the local ONNX model directory."
            )
        for path in (directory / cfg.model_file, directory / "tokenizer.json"):
            if not path.is_file():
                raise FileNotFoundError(f"Local embedding asset is missing: {path}")

        files = sorted(path for path in directory.rglob("*") if path.is_file())
        stats = tuple((path, path.stat()) for path in files)
        # Compare modification metadata, excluding atime which changes when files are read.
        fingerprint = tuple((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) for path, stat in stats)
        if self._embedder is None or self._asset_stats != fingerprint:
            digest = hashlib.sha256()
            digest.update(cfg.model_file.encode() + b"\0")
            for path in files:
                digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
                with path.open("rb") as stream:
                    file_digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        file_digest.update(block)
                digest.update(file_digest.digest())
            self._embedder = OnnxEmbedding(
                directory,
                model_file=cfg.model_file,
                model_id=cfg.model_id,
                batch_size=cfg.batch_size,
            )
            self._asset_stats = fingerprint
            self._model_digest = digest.hexdigest()
        return self._embedder, self._model_digest

    def _check_model(self, metadata: IndexMetadata, embedder: OnnxEmbedding, digest: str) -> None:
        if (metadata.model_id, metadata.model_digest, metadata.dimension) != (
            self.settings.model_id,
            digest,
            embedder.dimension,
        ):
            raise IndexUnavailableError("The embedding model differs from this index. Run 'hybridsearch rebuild'.")

    def _protected_paths(self) -> tuple[Path, ...]:
        cfg = self.settings
        return (cfg.index_path,) if cfg.model_dir is None else (cfg.index_path, cfg.model_dir)

    @contextmanager
    def _open_store(self, metadata: IndexMetadata, *, create: bool = False) -> Iterator[MilvusStore]:
        with MilvusStore(
            uri=str(self._index.path / metadata.database),
            dimension=metadata.dimension,
            _create_if_missing=create,
        ) as store:
            try:
                store._require_collection()
            except CollectionNotFoundError as exc:
                raise IndexUnavailableError(str(exc)) from exc
            yield store

    async def index(self, paths: Sequence[str | Path] | None = None, *, force: bool = False) -> IndexReport:
        """Index all configured roots or the selected subset."""
        if paths is not None and not paths:
            raise ValueError("An explicit indexing selection must contain at least one path.")
        selection = (
            self.settings.roots
            if paths is None
            else tuple((self.settings.project_dir / Path(path).expanduser()).absolute() for path in paths)
        )
        with self._index.locked(write=True):
            metadata = self._index.load()
            if metadata is not None and metadata.indexing != self._index.indexing_settings():
                raise IndexUnavailableError("Indexing settings differ from this index. Run 'hybridsearch rebuild'.")
            embedder, digest = self._model()
            if metadata is not None:
                self._check_model(metadata, embedder, digest)
                with self._open_store(metadata) as store:
                    return await self._index_paths(store, embedder, selection, force=force)
            return await self._build(embedder, digest, selection)

    async def rebuild(self) -> IndexReport:
        """Replace an index after the full new database has been built and checked."""
        with self._index.locked(write=True):
            previous = self._index.load(require_database=False)
            embedder, digest = self._model()
            return await self._build(embedder, digest, self.settings.roots, previous=previous, require_full=True)

    async def _build(
        self,
        embedder: OnnxEmbedding,
        digest: str,
        selection: tuple[Path, ...],
        *,
        previous: IndexMetadata | None = None,
        require_full: bool = False,
    ) -> IndexReport:
        metadata = self._index.new_metadata(digest, embedder.dimension)
        published = False
        try:
            with self._open_store(metadata, create=True) as store:
                report = await self._index_paths(store, embedder, selection)
            if require_full and report.failed_files:
                return replace(report, published=False)
            with self._open_store(metadata) as store:
                if store.count() != report.indexed_chunks:
                    raise RuntimeError("The new Milvus Lite index failed its row count check.")
            durable = self._index.publish(metadata)
            published = True
        finally:
            if not published:
                self._index.discard(metadata)
        if previous is not None and durable:
            self._index.discard(previous)
        return replace(report, published=True) if require_full else report

    async def _index_paths(
        self,
        store: MilvusStore,
        embedder: OnnxEmbedding,
        selection: tuple[Path, ...],
        *,
        force: bool = False,
    ) -> IndexReport:
        cfg = self.settings
        scan = scan_paths(
            selection,
            allowed_roots=cfg.roots,
            protected=self._protected_paths(),
            extensions=cfg.extensions,
            include=cfg.include,
            exclude=cfg.exclude,
            ignore_files=cfg.ignore_files,
        )
        total = 0
        indexed_files = 0
        failures = list(scan.failed_files)
        active = {str(item.path) for item in scan.files}
        for item in scan.files:
            try:
                total += await self._index_file(store, embedder, item.path, force=force)
                indexed_files += 1
            except Exception as exc:  # noqa: PERF203 - continue independently for each source
                failures.append(IndexFailure(str(item.path), format_error(exc)))
        if scan.cleanup_roots:
            for source in store.indexed_sources() - active:
                if any(Path(source).is_relative_to(root) for root in scan.cleanup_roots):
                    try:
                        store.delete_by_source(source)
                    except Exception as exc:
                        failures.append(IndexFailure(source, format_error(exc)))
        return IndexReport(total, len(scan.files), indexed_files, tuple(failures), scan.cleanup_skipped_roots)

    def _chunks(self, path: Path, text: str, *, chunk_settings: dict | None = None) -> list[Chunk]:
        settings = chunk_settings or self._index.indexing_settings()
        chunker = chunk_markdown if path.suffix.lower() in MARKDOWN_EXTENSIONS else chunk_text
        return chunker(
            text,
            source=str(path),
            max_chunk_size=settings["max_chunk_size"],
            overlap_lines=settings["overlap_lines"],
        )

    async def _index_file(self, store: MilvusStore, embedder: OnnxEmbedding, path: Path, *, force: bool = False) -> int:
        source = str(path)
        # Use the canonical path validated by the scanner. The reader rejects replaced symlinks.
        try:
            chunks = self._chunks(path, read_utf8_text_replace(path))
        except BinarySourceError:
            store.delete_by_source(source)
            return 0
        model = embedder.model_name
        by_id = {compute_chunk_id(c.source, c.start_line, c.end_line, c.content_hash, model): c for c in chunks}
        old_ids = store.hashes_by_source(source)
        new_chunks = [chunk for key, chunk in by_id.items() if force or key not in old_ids]
        indexed = await self._embed_and_store(store, embedder, new_chunks)
        stale = old_ids - by_id.keys()
        if stale:
            store.delete_by_hashes(sorted(stale))
        return indexed

    async def _embed_and_store(self, store: MilvusStore, embedder: OnnxEmbedding, chunks: list[Chunk]) -> int:
        batches = []
        for batch in _chunk_batches(chunks, embedder.batch_size):
            contents = [
                clean_content_for_embedding(chunk.content)
                if Path(chunk.source).suffix.lower() in MARKDOWN_EXTENSIONS
                else chunk.content
                for chunk in batch
            ]
            embeddings = await embedder.embed(contents)
            batches.append(_records_for_chunks(batch, embeddings, embedder.model_name))
        return sum(store.upsert(batch) for batch in batches)

    async def search(self, query: str, *, mode: SearchMode = "hybrid", top_k: int = 10) -> list[SearchHit]:
        """Search with hybrid, dense or BM25 retrieval."""
        _validate_search(query, mode, top_k)
        async with self.search_session() as session:
            return await session._search(query, mode, top_k)

    @asynccontextmanager
    async def search_session(self) -> AsyncIterator[SearchSession]:
        """Hold one index generation for a short series of sequential searches."""
        with self._index.locked(), ExitStack() as resources:
            session = SearchSession(self, self._index.require(), resources)
            try:
                yield session
            finally:
                session._engine = None
                session._store = None

    def expand(self, chunk_hash: str, *, context_lines: int = 0, section: bool = False) -> ExpandedText:
        """Read the indexed line range or Markdown section from the source file."""
        if not re.fullmatch(r"[0-9a-f]{16}", chunk_hash):
            raise ValueError("A chunk ID must contain 16 lowercase hexadecimal characters.")
        if type(context_lines) is not int or context_lines < 0 or (section and context_lines):
            raise ValueError("Choose either a non-negative context line count or section mode.")
        with self._index.locked():
            metadata = self._index.require()
            with self._open_store(metadata) as store:
                rows = store.query(filter_expr=f'chunk_hash == "{chunk_hash}"')
            if not rows:
                raise FileNotFoundError(f"Chunk not found: {chunk_hash}.")
            hit = rows[0]
            source = Path(hit["source"])
            if not source_in_scope(source, self.settings.roots, self._protected_paths()):
                raise OSError(f"Source is outside the configured roots or protected by the file policy: {source}")
            if section and source.suffix.lower() not in MARKDOWN_EXTENSIONS:
                raise ValueError("Section mode requires a Markdown source.")
            text = read_utf8_text_replace(source)
            chunks = self._chunks(source, text, chunk_settings=metadata.indexing)
            if not any(
                compute_chunk_id(c.source, c.start_line, c.end_line, c.content_hash, metadata.model_id) == chunk_hash
                for c in chunks
            ):
                raise OSError(f"Source changed since indexing: {source}. Run 'hybridsearch index'.")
            lines = text.split("\n")
            if section:
                start, end = section_bounds(lines, hit["start_line"], hit["heading_level"])
            else:
                start = max(0, hit["start_line"] - 1 - context_lines)
                end = min(len(lines), hit["end_line"] + context_lines)
            return ExpandedText(chunk_hash, str(source), hit["heading"], start + 1, end, "\n".join(lines[start:end]))

    def stats(self) -> IndexStats:
        """Return basic metadata and population for the active database."""
        with self._index.locked():
            metadata = self._index.require()
            with self._open_store(metadata) as store:
                return IndexStats(
                    str(self._index.path),
                    metadata.schema_version,
                    metadata.model_id,
                    metadata.dimension,
                    store.count(),
                    len(store.indexed_sources()),
                )

    def reset(self) -> bool:
        """Remove the derived index for this project."""
        if not self._index.path.is_dir():
            return False
        with self._index.locked():
            metadata = self._index.load(require_database=False)
            if metadata is None:
                return False
            self._index.current.unlink()
            if self._index.sync_directory():
                self._index.discard(metadata)
            return True

    def close(self) -> None:
        """Release the cached ONNX model."""
        self._embedder = None

    def __enter__(self) -> HybridSearch:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _validate_search(query: str, mode: SearchMode, top_k: int) -> None:
    if not query.strip() or type(top_k) is not int or top_k < 1:
        raise ValueError("Search requires a non-empty query and a positive top_k.")
    if mode not in ("hybrid", "dense", "bm25"):
        raise ValueError("Search mode must be hybrid, dense or bm25.")


class SearchSession:
    """A sequential search handle obtained from ``HybridSearch.search_session()``."""

    def __init__(self, engine: HybridSearch, metadata: IndexMetadata, resources: ExitStack) -> None:
        self._engine: HybridSearch | None = engine
        self._metadata = metadata
        self._resources = resources
        self._store: MilvusStore | None = None
        self._searching = False

    async def search(self, query: str, *, mode: SearchMode = "hybrid", top_k: int = 10) -> list[SearchHit]:
        """Search the session's index generation using the selected retrieval mode."""
        _validate_search(query, mode, top_k)
        return await self._search(query, mode, top_k)

    async def _search(self, query: str, mode: SearchMode, top_k: int) -> list[SearchHit]:
        engine = self._engine
        if engine is None:
            raise RuntimeError("The search session is closed.")
        if self._searching:
            raise IndexBusyError("The search session is already running a query.")
        self._searching = True
        try:
            embedder = None
            if mode != "bm25":
                embedder, digest = engine._model()
                engine._check_model(self._metadata, embedder, digest)
            if self._store is None:
                self._store = self._resources.enter_context(engine._open_store(self._metadata))
            store = self._store
            if embedder is None:
                return store.search_bm25(query, top_k=top_k)
            (embedding,) = await embedder.embed([query])
            # The owner may have exited the context while another task was embedding.
            if self._engine is None:
                raise RuntimeError("The search session is closed.")
            if mode == "dense":
                return store.search_dense(embedding, top_k=top_k)
            return store.search(embedding, query_text=query, top_k=top_k)
        finally:
            self._searching = False


def _chunk_batches(chunks: list[Chunk], batch_size: int) -> Iterator[list[Chunk]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    for i in range(0, len(chunks), batch_size):
        yield chunks[i : i + batch_size]


def _records_for_chunks(chunks: list[Chunk], embeddings: list[list[float]], model: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        chunk_id = compute_chunk_id(
            chunk.source,
            chunk.start_line,
            chunk.end_line,
            chunk.content_hash,
            model,
        )
        records.append(
            {
                "chunk_hash": chunk_id,
                "embedding": embedding,
                "content": chunk.content,
                "source": chunk.source,
                "heading": chunk.heading,
                "heading_level": chunk.heading_level,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
            }
        )
    return records
