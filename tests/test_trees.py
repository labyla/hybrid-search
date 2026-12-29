import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch
from hybridsearch.cli import cli
from hybridsearch.config import settings_for
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex
from hybridsearch.syntax import GRAMMARS, parse_source

from .test_read_only_missing import FakeEmbeddingProvider

EXAMPLES = {
    "javascript": "export const alpha = () => 1;\nfunction beta() { return alpha(); }",
    "typescript": "export function alpha(): number {return 1}\nconst beta = () => alpha();",
    "tsx": "export function alpha() {return <p/>}\nconst beta = () => alpha();",
    "java": "class Demo { int alpha() {return 1;}\nint beta(){return alpha();} }",
    "go": "func alpha() int {return 1}\nfunc beta() int {return alpha()}",
    "kotlin": "fun alpha(): Int = 1\nfun beta() = alpha()",
    "php": "<?php function alpha() {return 1;}\nfunction beta() {return alpha();}",
    "c_sharp": "class Demo { int alpha() => 1;\nint beta() => alpha(); }",
    "c": "int alpha(void) {return 1;}\nint beta(void){return alpha();}",
    "cpp": "int Demo::alpha(){return 1;}\nint Demo::beta(){return alpha();}",
    "rust": "fn alpha()->i32 {1}\nfn beta()->i32 {alpha()}",
}


@pytest.mark.parametrize("suffix", sorted(GRAMMARS))
def test_declarations_and_calls(suffix):
    result = parse_source(EXAMPLES[GRAMMARS[suffix]], suffix)
    assert ("alpha", 1) in result.definitions
    assert ("beta", 2) in result.definitions
    assert result.calls == [("alpha", 2)]
    assert {0, 1} <= result.starts


def test_ast_names_not_strings_and_imports():
    s = """// function fake() { ignore() }
import {
  item as local
} from './api'
export function pick() {
 const label = 'notCalled()'
 return local(label)
}"""
    result = parse_source(s, ".ts")
    assert result.calls == [("local", 7)]
    assert result.imports == {"local": ("./api", "item")}
    assert ("fake", 1) not in result.definitions
    assert ("pick", 5) in result.definitions


def test_partial_and_non_ascii():
    result = parse_source("/* café */ int alpha(void) {return 1;}\nint unfinished(", ".c")
    assert ("alpha", 1) in result.definitions
    assert not parse_source("// hello\n", ".js").starts


def test_verified_sources(tmp_path):
    (tmp_path / ".hybridsearch.toml").write_text(
        '[indexing]\nextensions=["ts","tsx","go"]\n[chunking]\ntree_sitter=true'
    )
    (tmp_path / "api.ts").write_text("export function item() {return 42}")
    (tmp_path / "view.tsx").write_text("import {item as local} from './api'\nconst render = () => local()")
    stale = tmp_path / "changed.go"
    stale.write_text(EXAMPLES["go"])
    hashes = {str(p): read_source(p)[1] for p in tmp_path.glob("*.*") if not p.name.startswith(".")}
    stale.write_text("func changed() {}")
    index = CodeIndex(settings_for(tmp_path), hashes)
    assert "changed" not in index.defs
    call, target = index.edges[str(tmp_path / "view.tsx")][0]
    assert (call.name, target.name) == ("local", "item")


def test_cli_index_expand_and_change(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HYBRIDSEARCH_INDEX_PATH", raising=False)
    cfg = tmp_path / ".hybridsearch.toml"
    cfg.write_text('[indexing]\nextensions=["rs"]\n[chunking]\nmax_chunk_size=32\ntree_sitter=true')
    (tmp_path / "lib.rs").write_text(EXAMPLES["rust"])
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "fixture"))
    result = CliRunner().invoke(
        cli,
        [
            "--project",
            str(tmp_path),
            "search",
            "where is alpha called",
            "--refresh",
            "--symbols",
            "--rank-pairs",
            "--top-k",
            "2",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    hits = json.loads(result.stdout)["data"]["hits"]
    assert [h["start_line"] for h in hits] == [2, 1]
    engine = HybridSearch(tmp_path)
    assert all(engine.expand(h["chunk_hash"]).content.strip() == h["content"] for h in hits)
    cfg.write_text(cfg.read_text().replace("true", "false"))
    assert HybridSearch(tmp_path).status().state == "incompatible"
    cfg.write_text("[chunking]\ntree_sitter=1")
    with pytest.raises(ValueError, match="tree_sitter"):
        settings_for(tmp_path)
