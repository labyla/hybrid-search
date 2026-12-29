"""Freshness checks and refresh-once search with a real Milvus Lite index."""

import json
import os
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch, IndexBusyError, IndexUnavailableError, RefreshError, core
from hybridsearch.cli import cli

from .test_read_only_missing import FakeEmbeddingProvider


@pytest.fixture
def model(monkeypatch):
    monkeypatch.delenv("HYBRIDSEARCH_MODEL_DIR", raising=False)
    monkeypatch.delenv("HYBRIDSEARCH_INDEX_PATH", raising=False)
    provider = FakeEmbeddingProvider()
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (provider, "fixture"))
    return provider


def invoke(project, *args, stdin=None):
    return CliRunner().invoke(cli, ["--project", str(project), *args], input=stdin)


async def test_missing_status_and_refresh_creation(tmp_path, model):
    engine = HybridSearch(tmp_path)
    result = invoke(tmp_path, "status", "--json")
    payload = json.loads(result.stdout)
    assert result.exit_code == 0 and payload["schema_version"] == 1
    assert payload["status"] == "ok" and payload["data"]["state"] == "missing"
    assert not engine.settings.index_path.exists()
    engine.settings.index_path.mkdir(parents=True)
    assert engine.status().state == "missing"
    assert not list(engine.settings.index_path.iterdir())
    (tmp_path / "note.md").write_text("connection timeout")
    hits = await engine.search("connection", refresh=True)
    assert hits[0]["content"] == "connection timeout"
    async with engine.search_session(refresh=True) as session:
        with pytest.raises(IndexBusyError):
            engine.status()
        with pytest.raises(IndexBusyError):
            await engine.search("connection", refresh=True)
        assert await session.search("connection", mode="bm25")
    assert engine.status().state == "fresh"


async def test_strict_changes_and_incremental_embeddings(tmp_path, model, monkeypatch):
    config = tmp_path / ".hybridsearch.toml"
    config.write_text(
        '[embedding]\ncross_file_batches = true\n[indexing]\nignore_files = [".gitignore"]\nexclude = ["skip*"]'
    )
    (tmp_path / ".gitignore").write_text("ignored.md\n")
    for name in ("keep", "edit", "remove", "rename", "ignored", "skip", ".hidden"):
        (tmp_path / f"{name}.md").write_text(name)
    (tmp_path / "binary.txt").write_bytes(b"\x00")
    engine = HybridSearch(tmp_path)
    await engine.index()
    edit = tmp_path / "edit.md"
    stat = edit.stat()
    edit.write_text("next")
    os.utime(edit, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    (tmp_path / "remove.md").unlink()
    (tmp_path / "rename.md").rename(tmp_path / "moved.md")
    (tmp_path / "empty.txt").touch()
    (tmp_path / "untracked.txt").write_text("novel")
    embedded = []

    async def record(texts):
        embedded.extend(texts)
        return await FakeEmbeddingProvider().embed(texts)

    monkeypatch.setattr(model, "embed", record)
    status = engine.status()
    assert status.state == "stale" and status.indexing_changed is False
    assert status.added == tuple(str(tmp_path / name) for name in ("empty.txt", "moved.md", "untracked.txt"))
    assert status.modified == (str(edit),)
    assert status.deleted == (str(tmp_path / "remove.md"), str(tmp_path / "rename.md"))
    assert status.unchanged == (str(tmp_path / "keep.md"),)
    assert not embedded
    assert await engine.search("next", mode="bm25", refresh=True)
    assert embedded == ["novel", "next"]
    assert engine.status().state == "fresh"
    (tmp_path / "empty.txt").write_text("  \n")
    assert engine.status().modified == (str(tmp_path / "empty.txt"),)
    await engine.search("next", mode="bm25", refresh=True)
    assert len(embedded) == 2
    (tmp_path / ".gitignore").write_text("ignored.md\nkeep.md\n")
    assert engine.status().deleted == (str(tmp_path / "keep.md"),)


async def test_incompatible_rules_and_owner_never_replace_index(tmp_path, model):
    (tmp_path / "note.md").write_text("original")
    engine = HybridSearch(tmp_path)
    await engine.index()
    metadata = engine._index.require()
    (tmp_path / ".hybridsearch.toml").write_text('[indexing]\nextensions = ["txt"]')
    for candidate in (engine, HybridSearch(tmp_path)):
        status = candidate.status()
        assert status.state == "incompatible" and status.indexing_changed
        with pytest.raises(IndexUnavailableError, match="settings"):
            await candidate.search("original", refresh=True)
    other = tmp_path / "other"
    other.mkdir()
    foreign = HybridSearch(other, index_path=engine.settings.index_path)
    assert foreign.status().state == "incompatible"
    with pytest.raises(IndexUnavailableError, match="belongs"):
        await foreign.search("original", refresh=True)
    assert engine._index.require() == metadata


async def test_legacy_read_only_then_upgrade_without_model(tmp_path, model, monkeypatch):
    source = tmp_path / "note.txt"
    source.write_text("needle")
    engine = HybridSearch(tmp_path)
    await engine.index()
    metadata = engine._index.require()
    sidecar = engine._index.source_file(metadata)
    sidecar.unlink()  # 0.1.3 has only the schema-1 manifest and database.
    before = engine._index.current.read_bytes()

    def missing():
        raise FileNotFoundError("missing ONNX")

    monkeypatch.setattr(engine, "_model", missing)
    diagnostic = engine.status()
    assert diagnostic.state == "unknown" and not diagnostic.unchanged
    assert "--refresh" in diagnostic.reason
    assert not sidecar.exists()
    assert await engine.search("needle", mode="bm25", refresh=True)
    assert engine._index.current.read_bytes() == before and sidecar.is_file()
    assert engine.status().state == "fresh"
    source.write_text("different")
    with pytest.raises(RefreshError, match="missing ONNX"):
        await engine.search("needle", mode="bm25", refresh=True)
    assert await engine.search("needle", mode="bm25")
    assert engine.status().state == "stale"


async def test_mounted_model_is_verified_without_initializing_onnx(tmp_path, model, monkeypatch):
    assets = tmp_path / "model"
    assets.mkdir()
    weights = assets / "model_quantized.onnx"
    weights.write_bytes(b"fixture")
    (assets / "tokenizer.json").write_bytes(b"{}")
    (tmp_path / "note.md").write_text("needle")
    engine = HybridSearch(tmp_path, model_dir=assets)
    digest = engine._asset_digest()
    monkeypatch.setattr(engine, "_model", lambda: (model, digest))
    await engine.index()
    reopened = HybridSearch(tmp_path, model_dir=assets)
    monkeypatch.setattr(reopened, "_model", lambda: pytest.fail("unexpected ONNX initialization"))
    assert reopened.status().state == "fresh"
    weights.write_bytes(b"other model")
    assert reopened.status().state == "incompatible"
    with pytest.raises(IndexUnavailableError, match="embedding model differs"):
        await reopened.search("needle", refresh=True)
    assert await reopened.search("needle", mode="bm25")


async def test_incomplete_walk_or_read_does_not_serve_or_prune(tmp_path, model, monkeypatch):
    source = tmp_path / "note.md"
    source.write_text("needle")
    engine = HybridSearch(tmp_path)
    await engine.index()

    def denied(path):
        raise PermissionError("cannot read")

    with monkeypatch.context() as patch:
        patch.setattr(core, "read_source", denied)
        assert engine.status().state == "unknown"
        with pytest.raises(RefreshError, match="cannot read"):
            await engine.search("needle", refresh=True)
    assert await engine.search("needle", mode="bm25")

    def incomplete(path, *, onerror):
        onerror(PermissionError("cannot walk"))
        return iter(())

    source.unlink()
    with monkeypatch.context() as patch:
        patch.setattr(os, "walk", incomplete)
        result = engine.status()
        assert result.state == "unknown" and not result.deleted and result.cleanup_skipped_roots
        with pytest.raises(RefreshError, match="cannot walk"):
            await engine.search("needle", refresh=True)
    assert await engine.search("needle", mode="bm25")
    assert await engine.search("needle", mode="bm25", refresh=True) == []


async def test_edit_during_first_refresh_is_not_published(tmp_path, model, monkeypatch):
    source = tmp_path / "note.md"
    source.write_text("before")
    engine = HybridSearch(tmp_path)

    async def race(texts):
        source.write_text("modified during embedding")
        return await FakeEmbeddingProvider().embed(texts)

    with monkeypatch.context() as patch:
        patch.setattr(model, "embed", race)
        with pytest.raises(RefreshError, match="changed during"):
            await engine.search("before", refresh=True)
    assert engine.status().state == "missing"
    assert await engine.search("modified", refresh=True)


def test_cli_refresh_once_for_batch_and_fail_closed(tmp_path, model, monkeypatch):
    note = tmp_path / "note.md"
    note.write_text("alpha")
    first = invoke(tmp_path, "search", "alpha", "--refresh", "--json")
    assert first.exit_code == 0 and json.loads(first.stdout)["data"]["hits"]
    note.write_text("bravo charlie")
    scan = Mock(wraps=core.scan_paths)
    monkeypatch.setattr(core, "scan_paths", scan)
    store = Mock(wraps=core.MilvusStore)
    monkeypatch.setattr(core, "MilvusStore", store)
    args = ("search-batch", "--input", "-", "--refresh", "--mode", "bm25")
    assert invoke(tmp_path, *args, stdin="[]").exit_code == 2
    scan.assert_not_called()
    batch = invoke(tmp_path, *args, stdin='["bravo","charlie"]')
    assert batch.exit_code == 0
    scan.assert_called_once()
    store.assert_called_once()
    results = json.loads(batch.stdout)["data"]["results"]
    assert [entry["query"] for entry in results] == ["bravo", "charlie"]
    assert all(entry["hits"][0]["content"] == "bravo charlie" for entry in results)

    def fail(path):
        raise PermissionError("unreadable")

    monkeypatch.setattr(core, "read_source", fail)
    diagnostic = invoke(tmp_path, "status", "--json")
    payload = json.loads(diagnostic.stdout)
    assert diagnostic.exit_code == 3 and payload["status"] == "partial"
    assert payload["data"]["state"] == "unknown"
    failed = invoke(tmp_path, *args, stdin='["bravo"]')
    assert failed.exit_code == 3 and not failed.stdout and "unreadable" in failed.stderr


async def test_refresh_replaces_legacy_overflow_chunks(tmp_path, model, monkeypatch):
    source = tmp_path / "entries.md"
    source.write_text("first row\nother row")
    (tmp_path / ".hybridsearch.toml").write_text("[chunking]\nmax_chunk_size = 16")
    engine = HybridSearch(tmp_path)
    # 0.1.4 replayed the first line and then split the combined text at character 16.
    old = [
        core.Chunk("first row", str(source), "", 0, 1, 1),
        core.Chunk("first row\nother", str(source), "", 0, 1, 2),
        core.Chunk("row", str(source), "", 0, 1, 2),
    ]
    with monkeypatch.context() as legacy:
        # Legacy builds had no acceleration cache.
        from contextlib import nullcontext

        legacy.setattr(core, "open_cache", lambda *_args: nullcontext(None))
        legacy.setattr(engine, "_chunks", lambda *_args: old)
        assert (await engine.index()).indexed_chunks == 3
    assert engine.status().state == "stale"
    assert (await engine.index()).indexed_chunks == 1
    assert engine.status().state == "fresh"
    assert engine.stats().indexed_chunks == 2
    hits = await engine.search("other", mode="bm25")
    assert engine.expand(hits[0]["chunk_hash"]).content == "other row"


async def test_cached_batch_refresh_and_force(tmp_path, model, monkeypatch):
    (tmp_path / ".hybridsearch.toml").write_text("[embedding]\ncross_file_batches = true\n")
    from unittest.mock import AsyncMock

    calls = AsyncMock(wraps=model.embed)
    monkeypatch.setattr(model, "embed", calls)
    model.batch_size = 2
    for i, body in enumerate(("aaa", "bbb", "ccc", "aaa", "d" * 100)):
        (tmp_path / f"{i}.txt").write_text(body)
    engine = HybridSearch(tmp_path)
    assert (await engine.index()).indexed_chunks == 5
    assert [call.args[0] for call in calls.await_args_list] == [["d" * 100], ["aaa", "bbb"], ["ccc"]]
    calls.reset_mock()
    engine = HybridSearch(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_chunks", Mock(side_effect=AssertionError("unexpected parse")))
        report = await engine.index()
        assert report.indexed_files == 5 and not report.failed_files
    (tmp_path / "0.txt").rename(tmp_path / "moved.txt")
    assert (await engine.index()).indexed_chunks == 1
    assert engine.status().state == "fresh"
    assert (await engine.rebuild()).published
    calls.assert_not_awaited()
    assert (await engine.index(force=True)).indexed_chunks == 5
    assert calls.await_count == 3


async def test_corrupt_cache_falls_back(tmp_path, model):
    engine = HybridSearch(tmp_path)
    (tmp_path / "a.txt").write_text("first")
    await engine.index()
    (engine.settings.index_path / "index-cache.sqlite3").write_bytes(b"broken")
    (tmp_path / "a.txt").write_text("other")
    assert (await engine.index()).indexed_chunks == 1
    assert engine.status().state == "fresh"
