import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch
from hybridsearch.cli import cli
from hybridsearch.config import settings_for
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex

from .test_read_only_missing import FakeEmbeddingProvider


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py","ts","tsx"]')
    (tmp_path / "calc.py").write_text("def calculateSum(x):\n    return x + 1")
    (tmp_path / "app.py").write_text("from .calc import calculateSum as add\nvalue = add(3)")
    (tmp_path / "test_calc.py").write_text("def test_calculateSum():\n    assert True")
    (tmp_path / "tool.ts").write_text("export function parseName() { return 1 }")
    (tmp_path / "widget.tsx").write_text("import { parseName as parse } from './tool';\nconst result = parse();")
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "fixture"))
    return tmp_path


def test_cli_hybrid_modes_and_intent(project):
    runner = CliRunner()

    def run(*args, stdin=None):
        return runner.invoke(cli, ["--project", str(project), *args], input=stdin)

    for args in [("--rank-pairs", "--mode", "dense"), ("--links", "--mode", "bm25"), ("--symbols", "--mode", "dense")]:
        assert run("search", "foo", "--top-k", "5", "--refresh", *args).exit_code == 2
    assert not (project / ".hybridsearch").exists()
    queries = ["calculateSum", "tests for calculateSum", "where is calculateSum called", "вызов parseName"]
    result = run(
        "search-batch",
        "--input",
        "-",
        "--refresh",
        "--symbols",
        "--links",
        "--top-k",
        "2",
        stdin=json.dumps(queries),
    )
    assert result.exit_code == 0, result.output
    results = json.loads(result.stdout)["data"]["results"]
    names = [[hit["source"].split("/")[-1] for hit in r["hits"]] for r in results]
    assert names[0][0] == "calc.py"
    assert names[1][0] == "test_calc.py"
    assert names[2] == ["app.py", "calc.py"]
    assert names[3] == ["widget.tsx", "tool.ts"]
    assert all(len(r["hits"]) <= 2 for r in results)
    hit = results[3]["hits"][1]
    assert HybridSearch(project).expand(hit["chunk_hash"]).content == hit["content"]


async def test_top_k_and_lazy_reuse(project, monkeypatch):
    engine = HybridSearch(project)
    async with engine.search_session(refresh=True) as session:
        store = session._store
        search = Mock(wraps=store.search)
        monkeypatch.setattr(store, "search", search)
        assert len(await session.search("calculateSum", top_k=1)) == 1
        assert search.call_args.kwargs["top_k"] == 1 and session._code is None
        monkeypatch.setattr(store, "search", lambda *_args, **_kwargs: [])
        hits = await session.search("calculateSum", symbols=True)
        assert hits[0]["source"] == str(project / "calc.py")
        prior = session._code
        await session.search("calculateSum", links=True)
        assert prior is not None and prior is session._code
    assert session._code is None


def test_skip_changed_malformed_and_ambiguous(project):
    (project / "broken.py").write_text("def unfinished(")
    (project / "dup.py").write_text("def foo(): pass\ndef foo(): pass\nfoo()")
    hashes = {str(p): read_source(p)[1] for p in project.glob("*.py")}
    (project / "calc.py").write_text("def replacement(): pass")
    code = CodeIndex(settings_for(project), hashes)
    assert not code.edges
    assert not {"replacement", "unfinished", "calculateSum"} & code.defs.keys()
