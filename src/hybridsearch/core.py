"""HybridSearch indexing and retrieval."""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .adaptive import compact
from .chunker import (
    MARKDOWN_EXTENSIONS,
    Chunk,
    chunk_declarations,
    chunk_markdown,
    chunk_python,
    chunk_text,
    clean_content_for_embedding,
    compute_chunk_id,
    section_bounds,
)
from .config import settings_for
from .embeddings import OnnxEmbedding
from .index_cache import open_cache, prepare_vectors
from .index_report import IndexFailure, IndexReport, format_error
from .io import BinarySourceError, read_source, read_utf8_text_replace
from .project import IndexBusyError, IndexMetadata, IndexUnavailableError, ProjectIndex
from .relevance import descriptive, rerank
from .scanner import ScanReport, scan_paths, source_in_scope
from .store import CollectionNotFoundError, MilvusStore, SearchHit
from .strategy import complete, intent, retry_dense
from .symbols import CodeIndex
from .syntax import GRAMMARS, parse_source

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


@dataclass(frozen=True)
class IndexStatus:
    state: Literal["fresh", "stale", "missing", "incompatible", "unknown"]
    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    failed_files: tuple[IndexFailure, ...] = ()
    cleanup_skipped_roots: tuple[str, ...] = ()
    reason: str = ""
    indexing_changed: bool | None = None


class RefreshError(RuntimeError):
    """The index could not be fully refreshed. No search was executed."""


@dataclass(frozen=True)
class _FileDelta:
    path: Path
    digest: str | None
    new_chunks: list[Chunk]
    stale_ids: set[str]
    existed: bool
    marker: str | None = None
    vectors: list[list[float]] | None = None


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
        self._roots = tuple(roots) if roots is not None else None
        self.settings = settings_for(
            project_dir,
            index_path=index_path,
            model_dir=model_dir,
            roots=self._roots,
        )
        self._index = ProjectIndex(self.settings)
        self._embedder: OnnxEmbedding | None = None
        self._asset_stats: tuple | None = None
        self._model_digest = ""

    def _asset_digest(self) -> str:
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
        if self._asset_stats != fingerprint:
            digest = hashlib.sha256()
            if cfg.profile != "bge-m3":
                digest.update(cfg.profile.encode() + b"\0")
            digest.update(cfg.model_file.encode() + b"\0")
            for path in files:
                digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
                with path.open("rb") as stream:
                    file_digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        file_digest.update(block)
                digest.update(file_digest.digest())
            self._embedder = None
            self._asset_stats = fingerprint
            self._model_digest = digest.hexdigest()
        return self._model_digest

    def _model(self) -> tuple[OnnxEmbedding, str]:
        digest = self._asset_digest()
        cfg = self.settings
        if self._embedder is None:
            self._embedder = OnnxEmbedding(
                cfg.model_dir,
                model_file=cfg.model_file,
                model_id=cfg.model_id,
                batch_size=cfg.batch_size,
                profile=cfg.profile,
                token_budget=cfg.token_budget,
            )
        return self._embedder, digest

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

    def _check_settings(self, metadata: IndexMetadata) -> None:
        if metadata.indexing != self._index.indexing_settings():
            raise IndexUnavailableError("Indexing settings differ from this index. Run 'hybridsearch rebuild'.")
        if metadata.model_id != self.settings.model_id:
            raise IndexUnavailableError("The configured model ID differs from this index.")

    def _check_assets(self, metadata: IndexMetadata) -> None:
        # BM25 and diagnostics also work with the model unmounted.
        directory = self.settings.model_dir
        if directory is None or not (directory / self.settings.model_file).is_file():
            return
        if self._asset_digest() != metadata.model_digest:
            raise IndexUnavailableError("The embedding model differs from this index. Run 'hybridsearch rebuild'.")

    def _rules_changed(self) -> bool:
        # A long-lived engine owns a fixed set of roots and indexing settings.
        current = settings_for(self.settings.project_dir, roots=self._roots)
        if (current.model_id, current.model_file) != (self.settings.model_id, self.settings.model_file):
            raise IndexUnavailableError("Embedding settings changed. Reopen HybridSearch.")
        return ProjectIndex(current).indexing_settings() != self._index.indexing_settings()

    def status(self) -> IndexStatus:
        """Compare current sources to the selected generation without loading ONNX."""
        indexing_changed = None
        try:
            if not self._index.has_state():
                return IndexStatus("missing")
            with self._index.locked():
                metadata = self._index.load()
                if metadata is None:
                    return IndexStatus("missing")
                if self._rules_changed():
                    return IndexStatus(
                        "incompatible", reason="Indexing settings changed. Reopen HybridSearch.", indexing_changed=True
                    )
                indexing_changed = metadata.indexing != self._index.indexing_settings()
                self._check_settings(metadata)
                self._check_assets(metadata)
                with self._open_store(metadata) as store:
                    return self._status(store, metadata)
        except IndexBusyError:
            raise
        except IndexUnavailableError as exc:
            return IndexStatus("incompatible", reason=str(exc), indexing_changed=indexing_changed)
        except Exception as exc:
            return IndexStatus("unknown", reason=format_error(exc), indexing_changed=indexing_changed)

    def _status(self, store: MilvusStore, metadata: IndexMetadata) -> IndexStatus:
        scan = self._scan(self.settings.roots)
        hashes = self._index.source_hashes(metadata)
        failures = list(scan.failed_files)
        added, modified, unchanged = [], [], []
        unverified = not self._index.source_file(metadata).is_file()
        deleted = self._deleted(store, scan, hashes)
        for item in scan.files:
            source = str(item.path)
            try:
                delta = self._file_delta(store, item.path, metadata.model_id)
                item.check_unchanged()
            except Exception as exc:
                failures.append(IndexFailure(source, format_error(exc)))
                continue
            known = source in hashes or delta.existed
            if delta.digest is None:
                if known:
                    deleted.add(source)
            elif not known:
                added.append(source)
            elif delta.new_chunks or delta.stale_ids or (source in hashes and hashes[source] != delta.digest):
                modified.append(source)
            elif source not in hashes:
                unverified = True
            else:
                unchanged.append(source)
        state = "stale" if added or modified or deleted else "fresh"
        reason = ""
        if unverified and state == "fresh":
            state = "unknown"
            reason = "Missing source hashes. Run index or search with --refresh to establish freshness."
        if failures or scan.cleanup_skipped_roots:
            state = "unknown"
        return IndexStatus(
            state,
            tuple(added),
            tuple(modified),
            tuple(sorted(deleted)),
            tuple(unchanged),
            tuple(failures),
            scan.cleanup_skipped_roots,
            reason=reason,
            indexing_changed=False,
        )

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
            if metadata is not None:
                self._check_settings(metadata)
            embedder, digest = self._model()
            if metadata is not None:
                self._check_model(metadata, embedder, digest)
                with self._open_store(metadata) as store:
                    return await self._index_paths(store, embedder, selection, metadata=metadata, force=force)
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
        session: SearchSession | None = None,
    ) -> IndexReport:
        metadata = session._metadata if session else self._index.new_metadata(digest, embedder.dimension)
        published = False
        try:
            with self._open_store(metadata, create=True) as store:
                report = await self._index_paths(store, embedder, selection, metadata=metadata)
            if require_full and (report.failed_files or report.cleanup_skipped_roots):
                return replace(report, published=False)
            with ExitStack() as checks:
                store = checks.enter_context(self._open_store(metadata))
                if store.count() != report.indexed_chunks:
                    raise RuntimeError("The new Milvus Lite index failed its row count check.")
                if session is not None:
                    session._resources.enter_context(checks.pop_all())
                    session._store = store
            durable = self._index.publish(metadata)
            published = True
        finally:
            if not published:
                if session is not None:
                    session._resources.close()
                self._index.discard(metadata)
        if previous is not None and durable:
            self._index.discard(previous)
        return replace(report, published=True) if require_full else report

    def _scan(self, selection: tuple[Path, ...]) -> ScanReport:
        cfg = self.settings
        return scan_paths(
            selection,
            allowed_roots=cfg.roots,
            protected=self._protected_paths(),
            extensions=cfg.extensions,
            include=cfg.include,
            exclude=cfg.exclude,
            ignore_files=cfg.ignore_files,
        )

    @staticmethod
    def _deleted(store: MilvusStore, scan: ScanReport, hashes: dict[str, str]) -> set[str]:
        if not scan.cleanup_roots:
            return set()
        active = {str(item.path) for item in scan.files}
        return {
            source
            for source in (store.indexed_sources() | hashes.keys()) - active
            if any(Path(source).is_relative_to(root) for root in scan.cleanup_roots)
        }

    async def _index_paths(
        self,
        store: MilvusStore,
        embedder: OnnxEmbedding | None,
        selection: tuple[Path, ...],
        *,
        metadata: IndexMetadata | None = None,
        force: bool = False,
    ) -> IndexReport:
        scan = self._scan(selection)
        hashes = self._index.source_hashes(metadata) if metadata else {}
        updated = hashes.copy()
        failures = list(scan.failed_files)
        total = indexed_files = 0
        model = embedder.model_name if embedder else self.settings.model_id

        def provider():
            nonlocal embedder
            if embedder is None:
                assert metadata is not None
                try:
                    embedder, digest = self._model()
                except FileNotFoundError as exc:
                    raise RefreshError(f"Refreshing new chunks requires the local embedding model. {exc}") from exc
                self._check_model(metadata, embedder, digest)
            return embedder

        async def flush(cache, window):
            nonlocal total, indexed_files
            vectors = {}
            if cache and self.settings.cross_file_batches:
                vectors = await prepare_vectors(
                    cache, provider, (_embedding_text(c) for _, d in window for c in d.new_chunks), force
                )
            markers = []
            for item, delta in window:
                source = str(item.path)
                try:
                    if delta.new_chunks:
                        texts = [_embedding_text(c) for c in delta.new_chunks]
                        if all(t in vectors for t in texts):
                            delta = replace(delta, vectors=[vectors[t] for t in texts])
                        else:
                            provider()
                    item.check_unchanged()
                    total += await self._index_file(store, embedder, delta)
                    if delta.new_chunks:
                        item.check_unchanged()
                    if delta.digest is None:
                        updated.pop(source, None)
                    else:
                        updated[source] = delta.digest
                    if delta.marker:
                        markers.append((delta.marker, b"ok"))
                    indexed_files += 1
                except (IndexUnavailableError, RefreshError):
                    raise
                except Exception as exc:
                    failures.append(IndexFailure(source, format_error(exc)))
            if cache and markers:
                cache.save(markers)

        with open_cache(self._index.path, metadata) as cache:
            window = []
            size = 0
            for item in scan.files:
                source = str(item.path)
                try:
                    delta = self._file_delta(
                        store, item.path, model, force=force, cache=cache, known=hashes.get(source)
                    )
                    item.check_unchanged()
                except Exception as exc:
                    failures.append(IndexFailure(source, format_error(exc)))
                    continue
                window.append((item, delta))
                size += len(delta.new_chunks)
                if size >= 256 or len(window) >= 256:
                    await flush(cache, window)
                    window = []
                    size = 0
            if window:
                await flush(cache, window)
        for source in self._deleted(store, scan, hashes):
            try:
                store.delete_by_source(source)
                updated.pop(source, None)
            except Exception as exc:  # noqa: PERF203
                failures.append(IndexFailure(source, format_error(exc)))
        if metadata and (updated != hashes or not self._index.source_file(metadata).exists()):
            self._index.save_sources(metadata, updated)
        return IndexReport(total, len(scan.files), indexed_files, tuple(failures), scan.cleanup_skipped_roots)

    def _chunks(self, path: Path, text: str, *, chunk_settings: dict | None = None) -> list[Chunk]:
        settings = chunk_settings or self._index.indexing_settings()
        chunker = chunk_markdown if path.suffix.lower() in MARKDOWN_EXTENSIONS else chunk_text
        if path.suffix == ".py" and settings.get("python_ast"):
            chunker = chunk_python
        if settings.get("tree_sitter") and path.suffix.lower() in GRAMMARS:
            return chunk_declarations(
                text,
                str(path),
                parse_source(text, path.suffix).starts,
                max_chunk_size=settings["max_chunk_size"],
                overlap_lines=settings["overlap_lines"],
            )
        return chunker(
            text,
            source=str(path),
            max_chunk_size=settings["max_chunk_size"],
            overlap_lines=settings["overlap_lines"],
        )

    def _file_delta(
        self, store: MilvusStore, path: Path, model: str, *, force: bool = False, cache=None, known=None
    ) -> _FileDelta:
        old_ids = store.hashes_by_source(str(path))
        try:
            text, digest = read_source(path)
        except BinarySourceError:
            return _FileDelta(path, None, [], old_ids, bool(old_ids))
        if cache and not force and known == digest and cache.get(cache.file_key(path, digest, old_ids)) == b"ok":
            return _FileDelta(path, digest, [], set(), bool(old_ids))
        chunks = self._chunks(path, text)
        by_id = {compute_chunk_id(c.source, c.start_line, c.end_line, c.content_hash, model): c for c in chunks}
        new_chunks = [chunk for key, chunk in by_id.items() if force or key not in old_ids]
        return _FileDelta(
            path,
            digest,
            new_chunks,
            old_ids - by_id.keys(),
            bool(old_ids),
            cache.file_key(path, digest, by_id) if cache else None,
        )

    async def _index_file(self, store: MilvusStore, embedder: OnnxEmbedding | None, delta: _FileDelta) -> int:
        indexed = 0
        if delta.vectors is not None:
            records = _records_for_chunks(
                delta.new_chunks, delta.vectors, embedder.model_name if embedder else self.settings.model_id
            )
            for batch in _chunk_batches(records, embedder.batch_size if embedder else 32):
                indexed += store.upsert(batch)
        elif delta.new_chunks:
            assert embedder is not None
            indexed = await self._embed_and_store(store, embedder, delta.new_chunks)
        if delta.stale_ids:
            store.delete_by_hashes(sorted(delta.stale_ids))
        return indexed

    async def _embed_and_store(self, store: MilvusStore, embedder: OnnxEmbedding, chunks: list[Chunk]) -> int:
        batches = []
        for batch in _chunk_batches(chunks, embedder.batch_size):
            contents = [_embedding_text(chunk) for chunk in batch]
            embeddings = await embedder.embed(contents)
            batches.append(_records_for_chunks(batch, embeddings, embedder.model_name))
        return sum(store.upsert(batch) for batch in batches)

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 10,
        refresh: bool = False,
        symbols: bool = False,
        links: bool = False,
        rank_pairs: bool = False,
        english_query: str | None = None,
        adaptive: bool = False,
        graph: bool = False,
        semantic: bool = False,
        caller_context: bool = False,
        complete_pairs: bool = False,
        functions: bool = False,
        auto: bool = False,
        retry: bool = False,
    ) -> list[SearchHit]:
        """Search with hybrid, dense or BM25 retrieval."""
        query = _agent_query(query, english_query)
        _validate_search(
            query,
            mode,
            top_k,
            symbols,
            links,
            rank_pairs,
            adaptive,
            graph,
            semantic,
            caller_context,
            complete_pairs,
            functions,
            auto,
            retry,
        )
        async with self.search_session(refresh=refresh) as session:
            return await session._search(
                query,
                mode,
                top_k,
                symbols,
                links,
                rank_pairs,
                adaptive,
                graph,
                semantic,
                caller_context,
                complete_pairs,
                functions,
                auto,
                retry,
            )

    async def _refreshed_session(self, resources: ExitStack) -> SearchSession:
        """Refresh under the caller's lock and keep the checked database open."""
        if self._rules_changed():
            raise IndexUnavailableError("Indexing settings changed. Reopen HybridSearch.")
        metadata = self._index.load()
        if metadata is None:
            embedder, digest = self._model()
            metadata = self._index.new_metadata(digest, embedder.dimension)
            session = SearchSession(self, metadata, resources)
            report = await self._build(embedder, digest, self.settings.roots, require_full=True, session=session)
        else:
            self._check_settings(metadata)
            self._check_assets(metadata)
            session = SearchSession(self, metadata, resources)
            session._store = resources.enter_context(self._open_store(metadata))
            report = await self._index_paths(session._store, None, self.settings.roots, metadata=metadata)
        self._check_refresh(report)
        return session

    @staticmethod
    def _check_refresh(report):
        if report.failed_files or report.cleanup_skipped_roots:
            errors = [f"{f.path}: {f.error}" for f in report.failed_files]
            raise RefreshError("Incomplete index refresh: " + "; ".join(errors or report.cleanup_skipped_roots))

    @asynccontextmanager
    async def search_session(self, *, refresh: bool = False) -> AsyncIterator[SearchSession]:
        """Hold one index generation for a short series of sequential searches."""
        with self._index.locked(write=refresh), ExitStack() as resources:
            if refresh:
                session = await self._refreshed_session(resources)
            else:
                session = SearchSession(self, self._index.require(), resources)
            try:
                yield session
            finally:
                session._engine = None
                session._store = None
                session._code = None
                session._graph = None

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
            (self._index.path / "navigation-v1.sqlite").unlink(missing_ok=True)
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


def _agent_query(query: str, english_query: str | None) -> str:
    """Use one agent-supplied English formulation across all retrieval channels."""
    if english_query is None:
        return query
    if not query.strip() or not isinstance(english_query, str) or not english_query.strip():
        raise ValueError("Both original and English queries must be non-empty.")
    return english_query


def _validate_search(
    query: str,
    mode: SearchMode,
    top_k: int,
    symbols: bool = False,
    links: bool = False,
    rank_pairs: bool = False,
    adaptive: bool = False,
    graph: bool = False,
    semantic: bool = False,
    caller_context: bool = False,
    complete_pairs: bool = False,
    functions: bool = False,
    auto: bool = False,
    retry: bool = False,
) -> None:
    if not query.strip() or type(top_k) is not int or top_k < 1:
        raise ValueError("Search requires a non-empty query and a positive top_k.")
    if mode not in ("hybrid", "dense", "bm25"):
        raise ValueError("Search mode must be hybrid, dense or bm25.")

    if mode != "hybrid" and (
        symbols
        or links
        or rank_pairs
        or graph
        or adaptive
        or semantic
        or caller_context
        or complete_pairs
        or functions
        or auto
        or retry
    ):
        raise ValueError("Code navigation options require hybrid mode.")


class SearchSession:
    """A sequential search handle obtained from ``HybridSearch.search_session()``."""

    def __init__(self, engine: HybridSearch, metadata: IndexMetadata, resources: ExitStack) -> None:
        self._engine: HybridSearch | None = engine
        self._metadata = metadata
        self._resources = resources
        self._code: CodeIndex | None = None
        self._graph: CodeIndex | None = None
        self._store: MilvusStore | None = None
        self._searching = False

    async def _refresh_open(self, selection):
        """Refresh under the daemon's exclusive session lock."""
        engine = self._engine
        if engine is None or self._searching or self._store is None:
            raise RuntimeError("Refresh requires an idle open session.")
        if engine._rules_changed() or engine._index.require() != self._metadata:
            raise IndexUnavailableError("Index changed. Restart daemon.")
        engine._check_settings(self._metadata)
        engine._check_assets(self._metadata)
        self._code = self._graph = None
        report = await engine._index_paths(self._store, None, selection, metadata=self._metadata)
        engine._check_refresh(report)

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 10,
        symbols: bool = False,
        links: bool = False,
        rank_pairs: bool = False,
        english_query: str | None = None,
        adaptive: bool = False,
        graph: bool = False,
        semantic: bool = False,
        caller_context: bool = False,
        complete_pairs: bool = False,
        functions: bool = False,
        auto: bool = False,
        retry: bool = False,
    ) -> list[SearchHit]:
        """Search the session's index generation using the selected retrieval mode."""
        query = _agent_query(query, english_query)
        _validate_search(
            query,
            mode,
            top_k,
            symbols,
            links,
            rank_pairs,
            adaptive,
            graph,
            semantic,
            caller_context,
            complete_pairs,
            functions,
            auto,
            retry,
        )
        return await self._search(
            query,
            mode,
            top_k,
            symbols,
            links,
            rank_pairs,
            adaptive,
            graph,
            semantic,
            caller_context,
            complete_pairs,
            functions,
            auto,
            retry,
        )

    async def _search(
        self,
        query: str,
        mode: SearchMode,
        top_k: int,
        symbols: bool = False,
        links: bool = False,
        rank_pairs: bool = False,
        adaptive: bool = False,
        graph: bool = False,
        semantic: bool = False,
        caller_context: bool = False,
        complete_pairs: bool = False,
        functions: bool = False,
        auto: bool = False,
        retry: bool = False,
        *,
        embedding=None,
    ) -> list[SearchHit]:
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
            if embedding is None:
                if hasattr(embedder, "embed_query"):
                    embedding = await embedder.embed_query(query)
                else:
                    (embedding,) = await embedder.embed([query])
            # The owner may have exited the context while another task was embedding.
            if self._engine is None:
                raise RuntimeError("The search session is closed.")
            if mode == "dense":
                return store.search_dense(embedding, top_k=top_k)
            kind = intent(query) if (auto or complete_pairs or functions or retry) else None
            if auto:
                symbols = graph = caller_context = True
                semantic = kind == "behavior"
            if complete_pairs:
                graph = caller_context = True
            expand = semantic and descriptive(query)
            depth = max(top_k, min(24, top_k * 3)) if expand else top_k
            hits = store.search(embedding, query_text=query, top_k=top_k)
            if expand and depth > top_k and len(hits) == top_k:
                hits = rerank(query, hits, store.search(embedding, query_text=query, top_k=depth))
            behavior = kind == "behavior"
            if retry and behavior:
                hits = retry_dense(store, embedding, query, hits, top_k)
            if auto and kind == "literal":
                literal = store.search_bm25(query, top_k=top_k)
                if literal:
                    hits = literal
            rank_pairs = rank_pairs or caller_context
            if not (symbols or links or rank_pairs or graph or functions):
                return compact(hits, top_k) if adaptive else hits
            code = self._graph if graph else self._code
            if code is None or (functions and code.functions is None):
                code = CodeIndex(
                    engine.settings,
                    engine._index.source_hashes(self._metadata),
                    graph=graph,
                    persistent=True,
                    functions=functions,
                )
                if graph:
                    self._graph = code
                else:
                    self._code = code
            if functions and behavior:
                hits = code.functions.enrich(query, hits, store, top_k)
            result = code.rank(
                store,
                query,
                hits,
                top_k,
                symbols=symbols,
                links=links,
                rank_pairs=rank_pairs or graph,
                adaptive=adaptive,
                caller_context=caller_context,
                neighbors=self._metadata.indexing.get("python_ast", False),
            )
            if complete_pairs and kind == "relation":
                result = complete(code, store, query, result, top_k)
                if adaptive:
                    result = compact(result, top_k)
            return result
        finally:
            self._searching = False


def _embedding_text(chunk: Chunk) -> str:
    return (
        clean_content_for_embedding(chunk.content)
        if Path(chunk.source).suffix.lower() in MARKDOWN_EXTENSIONS
        else chunk.content
    )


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
