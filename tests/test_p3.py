import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hybridsearch import HybridSearch
from hybridsearch.daemon import Service
from hybridsearch.events import SourceEvents
from hybridsearch.io import read_source
from hybridsearch.relevance import descriptive, rerank
from hybridsearch.symbols import CodeIndex


def test_events_and_audit(tmp_path):
    e = HybridSearch(tmp_path)
    f = tmp_path / "a.md"
    f.write_text("one")
    events = SourceEvents()
    try:
        events.arm(e._scan(e.settings.roots), e.settings)
        if hasattr(os, "O_EVTONLY"):
            assert events.clean()
            f.write_text("two")
            assert not events.clean()
            events.arm(e._scan(e.settings.roots), e.settings)
            (tmp_path / "folder").mkdir()
            assert not events.clean()
        events.deadline = 0
        assert not events.clean()
    finally:
        events.close()
    assert not events.clean()


def test_event_failure_falls_back(tmp_path, monkeypatch):
    e = HybridSearch(tmp_path)
    scan = e._scan(e.settings.roots)

    def fail(*args):
        raise OSError

    monkeypatch.setattr(os, "open", fail)
    events = SourceEvents()
    events.arm(scan, e.settings)
    assert not events.clean() and not events.count


def test_caller_evidence(tmp_path):
    f = tmp_path / "lib.py"
    f.write_text("def send(): pass\ndef first(): send()\ndef second(): send()\n")
    nav = CodeIndex(HybridSearch(tmp_path).settings, {str(f): read_source(f)[1]}, graph=True)
    call, target = nav._best_pair("where does second call send?", [], ["send", "second"], True, True)
    assert (call.line, target.line) == (3, 1)


def test_concept_rerank():
    def hit(i, text):
        return {"chunk_hash": str(i), "source": "demo.py", "content": text}

    original = [hit(i, "unrelated") for i in range(5)]
    extra = hit(6, "rejectInvalidNetworkPrefix")
    q = "why reject invalid network prefix"
    assert descriptive(q) and not descriptive("find definition of network_prefix")
    ranked = rerank(q, original, [*original, extra])
    assert ranked[:3] == original[:3] and extra in ranked and len(ranked) == 5


async def test_batch_isolation(tmp_path):
    engine = HybridSearch(tmp_path)
    s = Service(engine, 15, False, True, 4)
    s.prepare = AsyncMock()
    model = SimpleNamespace(embed_queries=AsyncMock(return_value=[[1], [2], [3]]))
    engine._model = lambda: (model, "test")
    engine._check_model = lambda *args: None

    async def perform(query, embedding, **kwargs):
        if query == "fail":
            raise ValueError("bad")
        return (query, embedding)

    s.session = SimpleNamespace(_metadata=None, _search=perform)

    async def issue(q):
        return await s.handle("search", project=str(tmp_path), query=q)

    a, b, c = await asyncio.gather(issue("a"), issue("fail"), issue("c"), return_exceptions=True)
    assert (a, c) == (("a", [1]), ("c", [3])) and isinstance(b, ValueError)
    assert s.batches == 1 and s.batched_queries == 3 and s.requests == 2
    with pytest.raises(ValueError):
        await issue(" ")
    assert not s.pending


async def test_open_refresh(tmp_path, monkeypatch):
    from .test_read_only_missing import FakeEmbeddingProvider

    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "test"))
    f = tmp_path / "a.md"
    f.write_text("initial")
    s = Service(HybridSearch(tmp_path), 10, True, True)

    async def query(text):
        return await s.dispatch("search", str(tmp_path), query=text, graph=True)

    try:
        await query("initial")
        store = s.session._store
        f.write_text("edited")
        assert "edited" in (await query("edited"))[0]["content"]
        assert s.session._store is store and s.reused_store == 1
        f.unlink()
        assert not await query("edited")
        assert s.session._store is store
    finally:
        await s.close()
