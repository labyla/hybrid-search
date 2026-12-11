import json
import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from hybridsearch import HybridSearch, SearchSession
from hybridsearch.cli import cli

from .test_project_index import write_source
from .test_read_only_missing import FakeEmbeddingProvider


@pytest.fixture
def command(tmp_path, monkeypatch):
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (FakeEmbeddingProvider(), "model-digest"))
    runner = CliRunner()

    def run(*args, stdin=None):
        return runner.invoke(cli, ["--project", str(tmp_path), *args], input=stdin)

    return run


def test_json_and_all_search_modes(command, tmp_path):
    note = write_source(tmp_path / "note.md", "# Сервис\n\nПроверка таймаута соединения.")  # noqa: RUF001
    report = command("index", "--json")
    assert report.exit_code == 0, report.output
    assert json.loads(report.stdout)["data"]["indexed_chunks"] == 1
    for mode in ("hybrid", "dense", "bm25"):
        result = command("search", "таймаута", "--mode", mode, "--json")
        payload = json.loads(result.stdout)
        assert result.exit_code == 0
        assert payload["schema_version"] == 1 and payload["status"] == "ok"
        assert payload["data"]["mode"] == mode
        (hit,) = payload["data"]["hits"]
        assert hit["source"] == str(note) and hit["start_line"] == 1
        assert "таймаута" in hit["content"]
    stats = json.loads(command("stats", "--json").stdout)["data"]
    assert stats["indexed_sources"] == 1 and stats["indexed_chunks"] == 1
    context = json.loads(command("expand", hit["chunk_hash"], "--section", "--json").stdout)["data"]
    assert context["end_line"] == 3 and context["content"] == note.read_text()
    assert command("expand", hit["chunk_hash"], "--section", "--context-lines", "1").exit_code == 2
    assert command("reset", "--json").exit_code == 2
    assert json.loads(command("reset", "--yes", "--json").stdout)["data"] == {"deleted": True}
    assert note.is_file()
    assert command("stats", "--json").exit_code == 4
    assert json.loads(command("rebuild", "--json").stdout)["data"]["published"] is True


def test_cli_partial_result_and_busy_codes(command, tmp_path):
    note = write_source(tmp_path / "present.md", "# Note\n\nAvailable content.")
    result = command("index", str(note), str(tmp_path / "missing.md"), "--json")
    assert result.exit_code == 3
    report = json.loads(result.stdout)
    assert report["status"] == "partial" and report["data"]["indexed_chunks"] == 1
    assert "missing.md" in result.stderr
    with HybridSearch(tmp_path)._index.locked():
        result = command("search", "available", "--mode", "bm25", "--json")
    assert result.exit_code == 5
    assert result.stdout == "" and "busy" in result.stderr


def test_search_batch_matches_single_searches(command, tmp_path, monkeypatch):
    write_source(tmp_path / "service.txt", "Таймаут подключения")
    write_source(tmp_path / "operations.txt", "Redis replication and timeout")
    assert command("index").exit_code == 0
    queries = ["таймаут", "redis", "таймаут"]
    content = json.dumps(queries, ensure_ascii=False).encode("utf-8")
    query_file = tmp_path / "queries.json"
    query_file.write_bytes(content)
    for mode in ("hybrid", "dense", "bm25"):
        if mode == "bm25":

            def no_model(self):
                pytest.fail("BM25 attempted to load the embedding model.")

            monkeypatch.setattr(HybridSearch, "_model", no_model)
        option = ["--mode", mode, "--top-k", "1"]
        if mode == "dense":
            batch = command("search-batch", "--input", str(query_file), *option)
        else:
            batch = command("search-batch", "--input", "-", *option, "--json", stdin=content)
        assert batch.exit_code == 0, batch.output
        expected = []
        for query in queries:
            single = command("search", query, *option, "--json")
            assert single.exit_code == 0, single.output
            expected.append({"query": query, "hits": json.loads(single.stdout)["data"]["hits"]})
        assert json.loads(batch.stdout) == {
            "schema_version": 1,
            "status": "ok",
            "data": {"mode": mode, "results": expected},
        }


def test_search_batch_validates_entire_input_before_index_lock(command, tmp_path):
    query_options = ("search-batch", "--input", "-", "--mode", "bm25")
    with HybridSearch(tmp_path)._index.locked(write=True):
        for invalid in (b"{", b"{}", b"[]", b'["valid", 0]', b'["valid", " "]', b'["\xff"]', b'["\\ud800"]'):
            result = command(*query_options, stdin=invalid)
            assert result.exit_code == 2 and not result.stdout and result.stderr, result.output
        busy = command(*query_options, stdin=b'["valid"]')
        assert busy.exit_code == 5 and not busy.stdout and "busy" in busy.stderr
    missing = command(*query_options, stdin=b'["valid"]')
    assert missing.exit_code == 4 and not missing.stdout and missing.stderr


def test_search_batch_failure_has_no_partial_json(command, tmp_path, monkeypatch):
    write_source(tmp_path / "service.txt", "Connection timeout")
    assert command("index").exit_code == 0
    search = SearchSession.search

    async def fail_second(self, query, **kwargs):
        if query == "fail":
            raise RuntimeError("controlled batch failure")
        return await search(self, query, **kwargs)

    monkeypatch.setattr(SearchSession, "search", fail_second)
    failed = command("search-batch", "--input", "-", "--mode", "bm25", stdin='["timeout", "fail"]')
    assert failed.exit_code == 1 and not failed.stdout and "controlled batch failure" in failed.stderr
    assert command("search", "timeout", "--mode", "bm25").exit_code == 0


def test_bm25_subprocess_runs_without_model_or_onnx_import(command, tmp_path):
    write_source(tmp_path / "гид.txt", "Таймаут подключения")
    assert command("index").exit_code == 0
    run_cli = """
import sys
from importlib.abc import MetaPathFinder
class DenyOnnxImport(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "onnxruntime" or fullname.startswith("onnxruntime."):
            raise AssertionError("BM25 imported ONNX Runtime")
sys.meta_path.insert(0, DenyOnnxImport())
from hybridsearch.cli import cli
cli()
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            run_cli,
            "--project",
            str(tmp_path),
            "--model-dir",
            str(tmp_path / "missing-model"),
            "search",
            "таймаут",
            "--mode",
            "bm25",
            "--json",
        ],
        env={**os.environ, "PYTHONIOENCODING": "cp1252:strict"},
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    (hit,) = json.loads(proc.stdout.decode("utf-8"))["data"]["hits"]
    assert hit["content"] == "Таймаут подключения"


def test_expand_reports_changed_source(command, tmp_path):
    note = write_source(tmp_path / "note.md", "# Note\n\nBefore edit.")
    assert command("index").exit_code == 0
    (hit,) = json.loads(command("search", "before", "--mode", "bm25", "--json").stdout)["data"]["hits"]
    note.write_text("# Note\n\nAfter edit.")
    result = command("expand", hit["chunk_hash"], "--json")
    assert result.exit_code == 1 and result.stdout == ""
    assert "Source changed since indexing" in result.stderr
