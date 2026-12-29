import asyncio
from types import SimpleNamespace

import pytest

from hybridsearch import HybridSearch
from hybridsearch.daemon import Service
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex


def test_persistent_navigation(tmp_path):
    cfg = HybridSearch(tmp_path).settings
    cfg.index_path.mkdir(parents=True)
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("from b import run\nrun()\n")
    b.write_text("def run(): return 1\n")

    def index():
        hashes = {str(p): read_source(p)[1] for p in tmp_path.glob("*.py")}
        cached = CodeIndex(cfg, hashes, graph=True, persistent=True)
        reference = CodeIndex(cfg, hashes, graph=True)
        for field in ("defs", "calls", "edges", "reverse", "by_name", "owners"):
            assert getattr(cached, field) == getattr(reference, field)
        return cached

    assert index().parsed_files == 2
    assert index().reused_links == 2
    b.write_text("def run(): return 2\n")
    assert index().reused_links == 1
    b.write_text("\ndef run(): return 2\n")
    assert index().edges[str(a)][0][1].line == 2
    b.rename(tmp_path / "other.py")
    assert not index().edges
    a.unlink()
    assert not index().calls


def test_stale_cache(tmp_path):
    cfg = HybridSearch(tmp_path).settings
    cfg.index_path.mkdir(parents=True)
    p = tmp_path / "a.py"
    p.write_text("def run(): pass")
    hashes = {str(p): read_source(p)[1]}
    assert CodeIndex(cfg, hashes, persistent=True).defs
    p.write_text("def new(): pass")
    assert not CodeIndex(cfg, hashes, persistent=True).defs


def test_watch(tmp_path):
    async def run():
        e = HybridSearch(tmp_path)
        service = Service(e, 10, True, True)
        path = tmp_path / "a.md"
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def session(refresh):
            assert refresh
            snapshot = {p.name: p.read_text() for p in tmp_path.glob("*.md")}

            async def search(query):
                e._embedder = True
                return snapshot

            yield SimpleNamespace(search=search)

        e.search_session = session

        async def get():
            return await service.dispatch("search", str(tmp_path), query="test")

        assert await get() == {}
        path.write_text("abc")
        assert await get() == {"a.md": "abc"}
        path.write_text("xyz")
        assert await get() == {"a.md": "xyz"}
        other = path.rename(tmp_path / "b.md")
        assert await get() == {"b.md": "xyz"}
        other.unlink()
        assert await get() == {}
        assert await get() == {}
        assert service.refreshes == 5
        assert service.loads == 1 and service.hits == 5
        with pytest.raises(ValueError):
            await service.dispatch("search", "other")
        await service.close()

    asyncio.run(run())


def test_daemon_cli(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    from hybridsearch import daemon
    from hybridsearch.cli import cli

    calls = []

    def request(engine, action, **kw):
        calls.append((action, kw))
        return [] if action == "search" else {"running": True}

    monkeypatch.setattr(daemon, "request", request)
    runner = CliRunner()
    for args in [
        ["daemon", "status"],
        ["search", "test", "--daemon", "--graph", "--refresh"],
        ["stats", "--performance"],
        ["doctor"],
        ["daemon", "stop"],
    ]:
        result = runner.invoke(cli, ["--project", str(tmp_path), *args, "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["status"] == "ok"
    assert calls[1][1]["graph"] and calls[1][1]["refresh"]
    assert calls[-1][0] == "stop"


async def test_error_and_expiry(tmp_path):
    e = HybridSearch(tmp_path)
    s = Service(e, 0.01, False, True)
    with pytest.raises(ValueError, match="Unknown"):
        await s.dispatch("invalid", str(tmp_path))
    await asyncio.wait_for(s.wait_idle(), 1)
    assert not s.session


def test_unusable_cache(tmp_path):
    cfg = HybridSearch(tmp_path).settings
    cfg.index_path.mkdir(parents=True)
    (cfg.index_path / "navigation-v1.sqlite").write_bytes(b"broken cache")
    p = tmp_path / "a.py"
    p.write_text("def run(): pass")
    assert CodeIndex(cfg, {str(p): read_source(p)[1]}, persistent=True).defs
