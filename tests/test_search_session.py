import asyncio
import subprocess
import sys
from pathlib import Path

import pymilvus
import pytest

from hybridsearch import HybridSearch, IndexBusyError, IndexUnavailableError
from hybridsearch import store as storage

from .test_read_only_missing import FakeEmbeddingProvider


@pytest.fixture
async def indexed(tmp_path, monkeypatch):
    model = FakeEmbeddingProvider()
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (model, "test-model"))
    note = tmp_path / "note.md"
    note.write_text("# Note\n\nOriginal text about timeout.", encoding="utf-8")
    with HybridSearch(tmp_path) as engine:
        assert (await engine.index()).indexed_chunks == 1
        yield engine, note, model


@pytest.fixture
def workers(monkeypatch):
    opened = []
    start = storage._start_local_database

    def track(path):
        server = start(path)
        opened.append((server._p, Path(server._uds_path), Path(server._lock_path), Path(server.args[4])))
        return server

    monkeypatch.setattr(storage, "_start_local_database", track)
    return opened


def assert_stopped(worker):
    process, *paths = worker
    assert process.returncode is not None
    assert all(not path.exists() for path in paths)


async def test_session_reuses_store_and_loads_model_lazily(indexed, monkeypatch, workers):
    engine, _, model = indexed
    model_calls = []

    def load():
        model_calls.append(True)
        return model, "test-model"

    monkeypatch.setattr(engine, "_model", load)
    async with engine.search_session() as session:
        assert not model_calls
        assert len(await session.search("timeout", mode="bm25")) == 1
        assert not model_calls
        assert len(await session.search("timeout", mode="dense")) == 1
        assert len(await session.search("timeout")) == 1
        assert model_calls and len(workers) == 1

    assert_stopped(workers[0])
    with pytest.raises(RuntimeError, match="session is closed"):
        await session.search("timeout")


async def test_session_holds_generation_and_lock_across_processes(indexed, tmp_path):
    engine, note, _ = indexed
    contender = HybridSearch(tmp_path)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "alt.txt").write_text("Different project with its own timeout.", encoding="utf-8")
    other = HybridSearch(sibling)
    database = engine._index.require().database

    async with engine.search_session() as session:
        assert "Original" in (await session.search("timeout", mode="bm25"))[0]["content"]
        note.write_text("# Note\n\nFresh timeout instructions.", encoding="utf-8")
        for operation in (contender.index, engine.rebuild):
            with pytest.raises(IndexBusyError):
                await operation()
        with pytest.raises(IndexBusyError):
            contender.reset()
        script = """
import sys
from click.testing import CliRunner
from hybridsearch.cli import cli

for args in (['search', 'timeout', '--mode', 'bm25'], ['index'], ['rebuild'], ['reset', '--yes']):
    result = CliRunner().invoke(cli, ['--project', sys.argv[1], *args, '--json'])
    assert result.exit_code == 5 and not result.stdout and 'busy' in result.stderr, result.output
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(tmp_path)], capture_output=True, timeout=15, check=False
        )
        assert result.returncode == 0, result.stderr

        assert (await other.index()).indexed_chunks == 1
        assert "Different project" in (await other.search("timeout", mode="bm25"))[0]["content"]
        assert "Original" in (await session.search("timeout", mode="bm25"))[0]["content"]

    assert (await contender.rebuild()).published is True
    assert engine._index.require().database != database
    assert "Fresh" in (await engine.search("timeout", mode="bm25"))[0]["content"]
    assert contender.reset()
    with pytest.raises(IndexUnavailableError):
        async with engine.search_session():
            pytest.fail("A reset index must not open a session.")


async def test_session_closes_store_after_exception(indexed, workers):
    engine, _, _ = indexed
    with pytest.raises(ValueError, match="controlled failure"):
        async with engine.search_session() as session:
            assert await session.search("timeout", mode="bm25")
            raise ValueError("controlled failure")

    (worker,) = workers
    assert_stopped(worker)
    assert engine.stats().indexed_chunks == 1


async def test_session_closes_store_on_cancellation(indexed, workers, monkeypatch):
    engine, _, model = indexed
    embedding = asyncio.Event()

    async def pause(_):
        embedding.set()
        await asyncio.Future()

    async def run():
        async with engine.search_session() as session:
            ready.set_result(session)
            await session.search("timeout")

    monkeypatch.setattr(model, "embed", pause)
    ready = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(run())
    try:
        session = await asyncio.wait_for(ready, timeout=5)
        await asyncio.wait_for(embedding.wait(), timeout=5)
        with pytest.raises(IndexBusyError):
            await session.search("timeout", mode="bm25")
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    (worker,) = workers
    assert_stopped(worker)
    assert await engine.search("timeout", mode="bm25")


async def test_interrupted_client_connection_reaps_started_worker(indexed, workers, monkeypatch):
    engine, _, _ = indexed

    def interrupt(**_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pymilvus, "MilvusClient", interrupt)
        with pytest.raises(KeyboardInterrupt):
            async with engine.search_session() as session:
                await session.search("timeout", mode="bm25")

    (worker,) = workers
    assert_stopped(worker)
    assert await engine.search("timeout", mode="bm25")
