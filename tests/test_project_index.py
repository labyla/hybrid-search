import errno
import os
from pathlib import Path

import pytest

from hybridsearch import HybridSearch
from hybridsearch.project import IndexBusyError, IndexUnavailableError
from hybridsearch.store import MilvusStore

from .test_read_only_missing import FakeEmbeddingProvider


@pytest.fixture
def local_model(monkeypatch):
    embedder = FakeEmbeddingProvider()
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (embedder, "fixed-model"))
    return embedder


def write_source(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_projects_can_share_a_model_but_cannot_share_a_database(tmp_path, local_model):
    first = tmp_path / "left" / "project"
    second = tmp_path / "right" / "project"
    model_dir = tmp_path / "model"
    a = write_source(first / "a.md", "# Left\n\nLeft needle.")
    b = write_source(second / "b.md", "# Right\n\nRight needle.")
    with HybridSearch(first, model_dir=model_dir) as left, HybridSearch(second, model_dir=model_dir) as right:
        await left.index()
        await right.index()
        assert left.settings.model_dir == right.settings.model_dir == model_dir
        assert left.settings.index_path != right.settings.index_path
        assert {hit["source"] for hit in await left.search("needle")} == {str(a)}
        assert {hit["source"] for hit in await right.search("needle")} == {str(b)}
        with pytest.raises(IndexUnavailableError, match="belongs"):
            await HybridSearch(second, index_path=left.settings.index_path).index()
        assert left.reset()
        assert {hit["source"] for hit in await right.search("needle")} == {str(b)}
    assert a.is_file() and b.is_file()


def test_project_discovery_distinguishes_worktrees(tmp_path, monkeypatch):
    repo = tmp_path / "main"
    worktree = tmp_path / "worktree"
    (repo / ".git").mkdir(parents=True)
    write_source(worktree / ".git", f"gitdir: {repo / '.git' / 'worktrees' / 'worktree'}")
    for project in (repo, worktree):
        nested = project / "docs" / "guides"
        nested.mkdir(parents=True)
        monkeypatch.chdir(nested)
        engine = HybridSearch()
        assert engine.settings.project_dir == project
        assert engine.settings.index_path == project / ".hybridsearch" / "index"


@pytest.mark.asyncio
async def test_busy_index_is_rejected_before_embedding(tmp_path, local_model):
    owner = HybridSearch(tmp_path)
    contender = HybridSearch(tmp_path)
    with owner._index.locked(write=True), pytest.raises(IndexBusyError):
        await contender.index()


@pytest.mark.asyncio
async def test_failed_embed_keeps_old_rows_and_failed_rebuild_keeps_active_database(tmp_path, local_model, monkeypatch):
    old = "# Note\n\nOriginal text before the outage."
    new = "# Note\n\nCurrent text after the outage."
    source = write_source(tmp_path / "note.md", old)
    with HybridSearch(tmp_path) as engine:
        await engine.index()
        original_database = engine._index.require().database
        source.write_text(new)

        async def fail_embeddings(texts):
            raise RuntimeError("controlled embedding failure")

        with monkeypatch.context() as patch:
            patch.setattr(local_model, "embed", fail_embeddings)
            assert (await engine.index()).status == "partial"
            report = await engine.rebuild()
            assert report.status == "partial" and report.published is False
        assert engine._index.require().database == original_database
        assert [hit["content"] for hit in await engine.search("text")] == [old]
        assert (await engine.index()).indexed_chunks == 1
        assert [hit["content"] for hit in await engine.search("text")] == [new]
        assert (await engine.index()).indexed_chunks == 0
        assert (await engine.rebuild()).published is True
        assert engine._index.require().database != original_database
        assert [hit["content"] for hit in await engine.search("text")] == [new]


@pytest.mark.asyncio
async def test_partial_walk_does_not_prune_unverified_sources(tmp_path, local_model, monkeypatch):
    source = write_source(tmp_path / "docs" / "note.md", "# Note\n\nExisting index data.")
    engine = HybridSearch(tmp_path)
    await engine.index()
    source.unlink()
    walk = os.walk

    def incomplete_walk(path, *, onerror):
        onerror(PermissionError(errno.EACCES, "controlled traversal error", str(source.parent)))
        return iter(())

    monkeypatch.setattr(os, "walk", incomplete_walk)
    failed = await engine.index()
    assert failed.status == "partial"
    assert failed.cleanup_skipped_roots == (str(tmp_path),)
    assert await engine.search("existing")
    monkeypatch.setattr(os, "walk", walk)
    assert (await engine.index()).status == "ok"
    assert await engine.search("existing") == []


@pytest.mark.asyncio
async def test_retry_converges_after_an_upsert_then_a_failed_delete(tmp_path, local_model, monkeypatch):
    source = write_source(tmp_path / "note.md", "# Note\n\nContent before edit.")
    engine = HybridSearch(tmp_path)
    await engine.index()
    source.write_text("# Note\n\nContent after edit.")

    def fail_delete(self, rows):
        raise RuntimeError("controlled delete failure")

    with monkeypatch.context() as patch:
        patch.setattr(MilvusStore, "delete_by_hashes", fail_delete)
        assert (await engine.index()).status == "partial"
    assert (await engine.index()).status == "ok"
    assert [row["content"] for row in await engine.search("content")] == ["# Note\n\nContent after edit."]


@pytest.mark.asyncio
async def test_changed_model_and_settings_require_rebuild(tmp_path, local_model, monkeypatch):
    write_source(tmp_path / "note.md", "# Note\n\nIndex settings.")
    engine = HybridSearch(tmp_path)
    await engine.index()
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (local_model, "new-model-same-dimension"))
    with pytest.raises(IndexUnavailableError, match="model differs"):
        await engine.index()
    with pytest.raises(IndexUnavailableError, match="model differs"):
        await engine.search("settings")
    write_source(tmp_path / ".hybridsearch.toml", "[chunking]\nmax_chunk_size = 1000")
    reopened = HybridSearch(tmp_path)
    with pytest.raises(IndexUnavailableError, match="settings differ"):
        await reopened.index()
    assert (await reopened.rebuild()).published is True
    assert await reopened.search("settings")
