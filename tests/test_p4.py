import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch
from hybridsearch.cli import cli
from hybridsearch.strategy import Functions, complete, intent, retry_dense
from hybridsearch.symbols import Site

from .test_read_only_missing import FakeEmbeddingProvider


def hit(n, text):
    return {"source": "tools.py", "start_line": n, "end_line": n, "content": text, "chunk_hash": str(n), "score": 0.5}


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ("validate", "lookup"),
        ("where is encode defined", "lookup"),
        ("show both sides of send", "relation"),
        ('where is "invalid path" emitted', "literal"),
        ("why reject negative port numbers", "behavior"),
    ],
)
def test_intent(q, expected):
    assert intent(q) == expected


@pytest.mark.parametrize("which", [0, 1])
def test_complete(which):
    pair = (Site("tools.py", 3, "send"), Site("tools.py", 1, "send"))
    code = SimpleNamespace(edges={"tools.py": [pair]}, reverse={}, owners={pair: "run"})
    chunks = [hit(3, "send()"), hit(1, "def send():")]
    store = Mock()
    store.at_line.return_value = [chunks[1 - which]]
    selected = [hit(9, "unrelated"), chunks[which]]
    assert complete(code, store, "show run and send", selected, 2) == [chunks[which], chunks[1 - which]]
    assert complete(code, store, "show run and send", selected, 1) == selected
    store.at_line.return_value = []
    assert complete(code, store, "show run and send", selected, 2) == selected


def test_function_match():
    index = Functions()
    index.add("tools.py", 'def check():\n    if n < 0:\n        raise ValueError("negative port number")', [(1, 3)])
    store = Mock()
    new = hit(3, 'raise ValueError("negative port number")')
    store.at_line.return_value = [new]
    primary = [hit(11, "x"), hit(12, "y")]
    result = index.enrich("why reject negative port number", primary, store, 2)
    assert result == [primary[0], new]
    store.at_line.assert_called_once_with("tools.py", 3)


def test_retry_gate():
    store = Mock()
    store.search_dense.return_value = [hit(2, "negative port number")]
    strong = [hit(1, "negative port number"), hit(3, "y")]
    assert retry_dense(store, [], "negative port number", strong, 2) == strong
    store.search_dense.assert_not_called()
    weak = [hit(1, "x"), hit(3, "y")]
    assert retry_dense(store, [], "negative port number", weak, 2) == [weak[0], hit(2, "negative port number")]
    store.search_dense.assert_called_once_with([], top_k=10)


def test_cli_modes(tmp_path, monkeypatch):
    (tmp_path / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]')
    (tmp_path / "tools.py").write_text("def send(): return 1\ndef run(): return send()")
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "test"))
    runner = CliRunner()
    args = [
        "--project",
        str(tmp_path),
        "search",
        "where does run call send",
        "--refresh",
        "--auto",
        "--functions",
        "--complete-pairs",
        "--retry",
        "--json",
    ]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["data"]["hits"]
    assert runner.invoke(cli, [*args, "--mode", "dense"]).exit_code == 2
