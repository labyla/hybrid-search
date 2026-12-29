import json
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch
from hybridsearch.chunker import chunk_python, chunk_text
from hybridsearch.cli import cli
from hybridsearch.config import settings_for
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex, Site

from .test_read_only_missing import FakeEmbeddingProvider


def test_chunks_boundaries_and_fallback():
    source = "a.py"
    args = {"source": source, "max_chunk_size": 45, "overlap_lines": 0}
    text = "def one():\n    return 'a'\n\n@deco\nasync def two():\n    return 'b'"
    chunks = chunk_python(text, **args)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 3), (4, 6)]
    assert chunks[-1].content.startswith("@deco")
    assert chunk_python("def x(", **args) == chunk_text("def x(", **args)


def test_reverse_and_neighbors(tmp_path):
    p = tmp_path / "fruit.py"
    p.write_text("def make_jam():\n    pass\n\ndef cook():\n" + "    pass\n" * 30 + "    make_jam()")
    code = CodeIndex(settings_for(tmp_path), {str(p): read_source(p)[1]})
    hit = {"chunk_hash": "mock", "source": str(p), "start_line": 1, "end_line": 2, "content": "def make_jam():"}
    assert code._best_pair("how to make jam", [hit], [], False)[0].line == 35
    assert not code._best_pair("unrelated", [hit], [], False)
    hit.update(start_line=5, end_line=7)
    assert code._near(Site(str(p), 35, "make_jam"), hit)
    assert code._best_pair("make jam", [hit], [], True)
    assert not code._best_pair("make jam", [hit], [], False)
    assert code.rank(Mock(), "unrelated", [hit], 2, symbols=True, links=True, rank_pairs=True) == [hit]


def test_options_and_expand(tmp_path, monkeypatch):
    cfg = tmp_path / ".hybridsearch.toml"
    cfg.write_text('[indexing]\nextensions=["py"]\n[chunking]\npython_ast=true\nmax_chunk_size=45')
    (tmp_path / "app.py").write_text("def build_item():\n    return 'x'\n\ndef load():\n    return build_item()")
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "fixture"))
    runner = CliRunner()
    args = [
        "--project",
        str(tmp_path),
        "search",
        "where is build_item called",
        "--rank-pairs",
        "--symbols",
        "--json",
        "--top-k",
        "2",
    ]
    assert runner.invoke(cli, [*args, "--mode", "dense"]).exit_code == 2
    result = runner.invoke(cli, [*args, "--refresh"])
    assert result.exit_code == 0, result.output
    hits = json.loads(result.stdout)["data"]["hits"]
    assert [h["start_line"] for h in hits] == [4, 1]
    engine = HybridSearch(tmp_path)
    for h in hits:
        assert engine.expand(h["chunk_hash"]).content.strip() == h["content"]
    cfg.write_text('[indexing]\nextensions=["py"]')
    assert HybridSearch(tmp_path).status().state == "incompatible"
    cfg.write_text('[chunking]\npython_ast="false"')
    with pytest.raises(ValueError):
        settings_for(tmp_path)


def test_pair_requires_both_rows(tmp_path):
    path = tmp_path / "module.py"
    path.write_text("def load_data(): pass\nload_data()")
    code = CodeIndex(settings_for(tmp_path), {str(path): read_source(path)[1]})
    store = Mock()
    store.at_line.return_value = []
    first = {"source": str(path), "chunk_hash": "first", "content": "unrelated", "start_line": 3, "end_line": 3}
    second = {"source": str(path), "chunk_hash": "call", "content": "load_data()", "start_line": 2, "end_line": 2}
    hits = [first, second]
    assert code.rank(store, "where is load_data called", hits, 2, symbols=False, links=False, rank_pairs=True) == hits
    store.at_line.assert_called_once_with(str(path), 1)
