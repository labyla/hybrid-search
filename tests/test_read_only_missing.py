from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from click.testing import CliRunner

from hybridsearch import core as core_module
from hybridsearch.cli import cli
from hybridsearch.embeddings import DEFAULT_MODEL
from hybridsearch.store import MilvusStore


class FakeEmbeddingProvider:
    dimension = 4
    model_name = DEFAULT_MODEL
    batch_size = 8

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


@pytest.fixture(autouse=True)
def fake_embedding_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core_module.HybridSearch, "_model", lambda _self: (FakeEmbeddingProvider(), "model-digest"))


def _collections(uri: Path) -> list[str]:
    with MilvusStore(uri=str(uri), dimension=None) as store:
        return store._client.list_collections()


def _storage_digest(uri: Path) -> str:
    digest = hashlib.sha256()
    paths = [uri] if uri.is_file() else sorted(path for path in uri.rglob("*") if path.is_file())
    for path in paths:
        digest.update(str(path.relative_to(uri.parent)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.mark.asyncio
async def test_python_search_missing_lite_path_does_not_create_storage(tmp_path: Path) -> None:
    uri = tmp_path / "nested" / "missing.db"
    ms = core_module.HybridSearch(index_path=uri)
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            await ms.search("query")
    finally:
        ms.close()

    assert not uri.parent.exists()


@pytest.mark.asyncio
async def test_python_search_missing_collection_preserves_existing_database(tmp_path: Path) -> None:
    uri = tmp_path / "existing.db"
    seed = MilvusStore(uri=str(uri), collection="present", dimension=4, _create_if_missing=True)
    seed.close()
    before = _collections(uri)
    before_digest = _storage_digest(uri)

    ms = core_module.HybridSearch(tmp_path, index_path=tmp_path)
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            await ms.search("query")
    finally:
        ms.close()

    assert _storage_digest(uri) == before_digest
    assert _collections(uri) == before == ["present"]


def test_dimension_none_missing_lite_path_does_not_create_storage(tmp_path: Path) -> None:
    uri = tmp_path / "nested" / "missing.db"
    store = MilvusStore(uri=str(uri), collection="missing", dimension=None)
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            store.count()
    finally:
        store.close()

    assert not uri.parent.exists()


def test_default_known_dimension_search_missing_lite_path_does_not_create_storage(tmp_path: Path) -> None:
    uri = tmp_path / "nested" / "missing.db"
    store = MilvusStore(uri=str(uri), collection="missing", dimension=4)
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            store.search([1.0, 0.0, 0.0, 0.0], query_text="missing")
    finally:
        store.close()

    assert not uri.parent.exists()


def test_default_known_dimension_search_missing_collection_preserves_existing_database(tmp_path: Path) -> None:
    uri = tmp_path / "existing.db"
    seed = MilvusStore(uri=str(uri), collection="present", dimension=4, _create_if_missing=True)
    seed.close()
    before = _collections(uri)
    before_digest = _storage_digest(uri)

    store = MilvusStore(uri=str(uri), collection="missing", dimension=4)
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            store.search([1.0, 0.0, 0.0, 0.0], query_text="missing")
    finally:
        store.close()

    assert _storage_digest(uri) == before_digest
    assert _collections(uri) == before == ["present"]


@pytest.mark.asyncio
async def test_python_index_and_index_file_lazily_create_collection(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    note = docs / "note.md"
    note.write_text("# Note\n\nIndex me.\n", encoding="utf-8")

    for label, paths in (("directory", None), ("file", [note])):
        index_path = tmp_path / label
        with core_module.HybridSearch(tmp_path, roots=[docs], index_path=index_path) as engine:
            assert not index_path.exists()
            assert (await engine.index(paths)).indexed_chunks == 1
        assert _collections(next(index_path.glob("index-*.db"))) == [MilvusStore.DEFAULT_COLLECTION]


def test_direct_store_upsert_lazily_creates_collection(tmp_path: Path) -> None:
    uri = tmp_path / "nested" / "direct.db"
    store = MilvusStore(uri=str(uri), collection="direct", dimension=4)
    try:
        assert not uri.parent.exists()
        assert (
            store.upsert(
                [
                    {
                        "embedding": [1.0, 0.0, 0.0, 0.0],
                        "content": "Direct write",
                        "source": "direct.md",
                        "heading": "",
                        "chunk_hash": "direct-hash",
                        "heading_level": 0,
                        "start_line": 1,
                        "end_line": 1,
                    }
                ]
            )
            == 1
        )
    finally:
        store.close()

    assert _collections(uri) == ["direct"]


def test_missing_read_calls_no_milvus_create_or_load_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = dict.fromkeys(("client", "schema", "index", "create", "load"), 0)

    class Builder:
        def add_field(self, **_kwargs) -> None:
            pass

        def add_function(self, _function) -> None:
            pass

        def add_index(self, **_kwargs) -> None:
            pass

    class Client:
        def __init__(self, **_kwargs) -> None:
            calls["client"] += 1

        def has_collection(self, _collection: str) -> bool:
            return False

        def create_schema(self, **_kwargs) -> Builder:
            calls["schema"] += 1
            return Builder()

        def prepare_index_params(self) -> Builder:
            calls["index"] += 1
            return Builder()

        def create_collection(self, **_kwargs) -> None:
            calls["create"] += 1

        def load_collection(self, *_args, **_kwargs) -> None:
            calls["load"] += 1

        def close(self) -> None:
            pass

    monkeypatch.setattr("pymilvus.MilvusClient", Client)
    uri = tmp_path / "nested" / "missing.db"

    store = MilvusStore(uri=str(uri), collection="missing", dimension=4)
    try:
        with pytest.raises(RuntimeError, match="does not exist"):
            store.search([1.0, 0.0, 0.0, 0.0], query_text="missing")
    finally:
        store.close()

    assert calls == {"client": 0, "schema": 0, "index": 0, "create": 0, "load": 0}
    assert not uri.parent.exists()


def test_describe_collection_failure_is_not_swallowed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    failure = RuntimeError("describe failed")

    class Client:
        def __init__(self, **_kwargs) -> None:
            pass

        def has_collection(self, _collection: str) -> bool:
            return True

        def describe_collection(self, _collection: str):
            raise failure

        def load_collection(self, *_args, **_kwargs) -> None:
            pass

    monkeypatch.setattr("pymilvus.MilvusClient", Client)
    db = tmp_path / "fake.db"
    db.touch()

    with pytest.raises(RuntimeError, match="describe failed") as exc_info:
        MilvusStore(uri=str(db), collection="present", dimension=4)

    assert exc_info.value is failure


def test_has_collection_failure_is_not_reclassified(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    failure = RuntimeError("authorization failed")

    class Client:
        def __init__(self, **_kwargs) -> None:
            pass

        def has_collection(self, _collection: str) -> bool:
            raise failure

    monkeypatch.setattr("pymilvus.MilvusClient", Client)
    db = tmp_path / "fake.db"
    db.touch()

    with pytest.raises(RuntimeError, match="authorization failed") as exc_info:
        MilvusStore(uri=str(db), collection="unknown", dimension=4)

    assert exc_info.value is failure


def test_cli_missing_reads_are_actionable_and_non_mutating(tmp_path: Path) -> None:
    index = tmp_path / "missing"
    result = CliRunner().invoke(cli, ["--index-path", str(index), "search", "query", "--json"])
    assert result.exit_code == 4
    assert "hybridsearch index" in result.stderr
    assert result.stdout == ""
    assert not index.exists()


def test_cli_index_lazily_creates_collection(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("# Note\n\nCLI write.\n", encoding="utf-8")
    index = tmp_path / "index"
    result = CliRunner().invoke(cli, ["--project", str(tmp_path), "--index-path", str(index), "index", str(docs)])
    assert result.exit_code == 0
    assert _collections(next(index.glob("index-*.db"))) == [MilvusStore.DEFAULT_COLLECTION]
