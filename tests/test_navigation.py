"""Cross-file navigation, conservative abstention and adaptive result boundaries."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch
from hybridsearch.adaptive import compact, select_size
from hybridsearch.cli import cli
from hybridsearch.config import settings_for
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex

from .test_read_only_missing import FakeEmbeddingProvider


def project(root, files):
    (root / ".hybridsearch.toml").write_text(
        '[indexing]\nextensions=["py","ts","tsx","js","jsx"]\n[chunking]\npython_ast=true\ntree_sitter=true\n'
    )
    hashes = {}
    for rel, body in files.items():
        p = root / rel
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(body)
        hashes[str(p)] = read_source(p)[1]
    return hashes


@pytest.mark.parametrize(
    "statement,call",
    [
        ("from . import core as mod", "mod.load_item"),
        ("from pkg import core", "core.load_item"),
        ("import pkg.core as lib", "lib.load_item"),
        ("import pkg.core", "pkg.core.load_item"),
        ("from .core import load_item as get", "get"),
        ("from .api import render as fetch", "fetch"),
    ],
)
def test_module_edges(tmp_path, statement, call):
    hashes = project(
        tmp_path,
        {
            "pkg/core.py": "def load_item(): pass",
            "pkg/api.py": "from .core import load_item as render",
            "pkg/client.py": f"{statement}\ndef run(): return {call}()",
        },
    )
    graph = CodeIndex(settings_for(tmp_path), hashes, graph=True)
    [(site, target)] = graph.by_name["load_item"]
    assert Path(site.source).name == "client.py" and site.line == 2
    assert Path(target.source).name == "core.py" and target.line == 1
    assert graph.reverse[target.source] == [(site, target)]
    assert graph.owners[(site, target)] == "run"


@pytest.mark.parametrize(
    "body",
    [
        "def run(lib): return lib.render()",
        "def run():\n    lib = obj\n    return lib.render()",
        "def run(): return other.render()",
    ],
)
def test_no_shadow_or_unbound_receiver(tmp_path, body):
    hashes = project(tmp_path, {"lib.py": "def render(): pass", "app.py": "import lib\n" + body})
    assert not CodeIndex(settings_for(tmp_path), hashes, graph=True).owners


def test_ambiguous_stale_and_cycles(tmp_path):
    hashes = project(
        tmp_path,
        {
            "x/lib.py": "def act(): pass",
            "y/lib.py": "def act(): pass",
            "app.py": "import lib\nlib.act()\nfrom a import walk\nwalk()\nimport old\nold.read()",
            "a.py": "from b import walk",
            "b.py": "from a import walk",
            "old.py": "def read(): pass",
        },
    )
    (tmp_path / "old.py").write_text("def read(): return 42")
    assert not CodeIndex(settings_for(tmp_path), hashes, graph=True).owners


@pytest.mark.parametrize("suffix", [".js", ".ts", ".tsx"])
@pytest.mark.parametrize(
    "statement,call",
    [
        ("import * as tools from './api'", "tools.format"),
        ("import { format as work } from './api'", "work"),
        ("import main from './internal'", "main"),
    ],
)
def test_es_edges(tmp_path, suffix, statement, call):
    hashes = project(
        tmp_path,
        {
            "internal" + suffix: "export default function render() {}",
            "api" + suffix: "export { default as format } from './internal.js';",
            "client" + suffix: f"{statement};\nfunction use() {{ return {call}(); }}",
        },
    )
    graph = CodeIndex(settings_for(tmp_path), hashes, graph=True)
    [(site, target)] = graph.by_name["render"]
    assert site.line == 2 and target.name == "render"


def test_js_shadow(tmp_path):
    hashes = project(
        tmp_path,
        {
            "m.ts": "export function work() {}",
            "client.ts": "import * as lib from './m';\nfunction test(lib) {lib.work()}",
        },
    )
    assert not CodeIndex(settings_for(tmp_path), hashes, graph=True).owners


def test_compact_is_line_safe():
    def row(source, start, end, text):
        return {"source": source, "start_line": start, "end_line": end, "content": text, "chunk_hash": str(start)}

    center = row("a", 2, 3, "b\nc")
    left = row("a", 1, 2, "a\nb")
    right = row("a", 3, 4, "c\nd")
    split = row("a", 3, 6, "c\nd")
    other = row("b", 2, 3, "b\nc")
    different = row("a", 3, 4, "x\ny")
    result = compact([center, left, center, right, split, other, different], 9)
    assert [r["content"] for r in result] == ["b\nc", "a", "d", "c\nd", "b\nc", "x\ny"]
    assert result[1]["end_line"] == 1 and result[2]["start_line"] == 4
    assert left["end_line"] == 2 and result[2]["chunk_hash"] == right["chunk_hash"]
    assert compact([center, left], 1) == [center]


def test_size_fallbacks():
    assert select_size("define load", 5, [1], ["load"], {"load": [1]}, False, False, False) == 1
    assert select_size("define load", 5, [1], ["load"], {"load": [1, 2]}, False, False, False) == 5
    assert select_size("what is a record", 5, [], [], {}, False, False, False) == 5
    assert select_size("call and definition of load", 5, [1, 2], ["load"], {"load": [1]}, True, False, True) == 2


async def test_mixed_session(tmp_path, monkeypatch):
    project(
        tmp_path,
        {
            "lib.py": "def load_item(): return 42",
            "client.py": "import lib\nlib.load_item()",
            "extra.py": "def more(): return 2",
        },
    )
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "test"))
    with HybridSearch(tmp_path) as engine:
        await engine.index()
        async with engine.search_session() as session:
            query = "show call and definition of load_item"
            opts = {"symbols": True, "rank_pairs": True, "top_k": 5}
            before = await session.search(query, **opts)
            short = await session.search(query, graph=True, adaptive=True, **opts)
            assert [Path(h["source"]).name for h in short] == ["client.py", "lib.py"]
            assert before == await session.search(query, **opts)
            assert len(await session.search(query, graph=True, adaptive=True, top_k=1)) == 1
        for hit in short:
            assert hit["content"] in engine.expand(hit["chunk_hash"]).content


def test_cli_options(tmp_path, monkeypatch):
    project(tmp_path, {"lib.py": "def say_hello(): pass", "app.py": "import lib\nlib.say_hello()"})
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "test"))
    runner = CliRunner()
    query = "call and definition of say_hello"
    for mode in ("search", "search-batch"):
        args = [
            "--project",
            str(tmp_path),
            mode,
            *([query] if mode == "search" else ["--input", "-"]),
            "--graph",
            "--adaptive",
            "--refresh",
            "--json",
        ]
        response = runner.invoke(cli, args, input=json.dumps([query]))
        assert response.exit_code == 0, response.output
        data = json.loads(response.output)["data"]
        assert len((data if mode == "search" else data["results"][0])["hits"]) == 2
        assert runner.invoke(cli, [*args, "--mode", "bm25"], input=json.dumps([query])).exit_code == 2


def test_js_two_exports_on_one_line(tmp_path):
    hashes = project(
        tmp_path,
        {"tools.js": "export const one = () => 1, two = () => 2;", "use.js": "import { one } from './tools'; one();"},
    )
    graph = CodeIndex(settings_for(tmp_path), hashes, graph=True)
    [(site, target)] = graph.by_name["one"]
    assert target.name == "one"
    assert site.line == 1
