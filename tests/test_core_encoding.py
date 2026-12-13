from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hybridsearch.core import HybridSearch


class FakeEmbedder:
    @property
    def model_name(self) -> str:
        return "fake"

    @property
    def dimension(self) -> int:
        return 4

    @property
    def batch_size(self) -> int:
        return 32

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dimension for _ in texts]


class RecordingStore:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def _ensure_collection_for_write(self) -> None:
        pass

    def hashes_by_source(self, source: str) -> set[str]:
        return set()

    def delete_by_hashes(self, hashes: list[str]) -> None:
        pass

    def upsert(self, records: list[dict[str, Any]]) -> int:
        self.records.extend(records)
        return len(records)


@pytest.mark.asyncio
async def test_index_file_replaces_invalid_utf8_bytes(tmp_path: Path) -> None:
    note = tmp_path / "bad.md"
    note.write_bytes(b"# Bad UTF-8\n\nThis line has an invalid byte: \xff.\n")
    ms, store = HybridSearch(tmp_path), RecordingStore()

    delta = ms._file_delta(store, note, FakeEmbedder().model_name)
    indexed = await ms._index_file(store, FakeEmbedder(), delta)

    assert indexed == 1
    assert store.records[0]["content"] == "# Bad UTF-8\n\nThis line has an invalid byte: \ufffd."
