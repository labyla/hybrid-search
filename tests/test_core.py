"""Integration tests for the HybridSearch core class.

Requires HYBRIDSEARCH_TEST_MODEL_DIR to be set.
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("HYBRIDSEARCH_TEST_MODEL_DIR"),
    reason="HYBRIDSEARCH_TEST_MODEL_DIR not set",
)


@pytest.fixture
def mem(tmp_path: Path):
    from hybridsearch.core import HybridSearch

    m = HybridSearch(
        project_dir=tmp_path,
        index_path=tmp_path / "index",
        model_dir=os.environ["HYBRIDSEARCH_TEST_MODEL_DIR"],
    )
    yield m
    m.close()


@pytest.fixture
def sample_dir(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "notes.md").write_text(
        "# Python Tips\n\n"
        "Use list comprehensions for cleaner code.\n\n"
        "## Virtual Environments\n\n"
        "Always use virtual environments for project isolation.\n"
    )
    (d / "recipes.md").write_text(
        "# Cooking\n\n"
        "## Pasta\n\n"
        "Boil water, add salt, cook pasta for 10 minutes.\n\n"
        "## Salad\n\n"
        "Mix greens, tomatoes, and dressing.\n"
    )
    return d


@pytest.mark.asyncio
async def test_index_and_search(mem, sample_dir: Path):
    n = (await mem.index([sample_dir])).indexed_chunks
    assert n > 0

    results = await mem.search("virtual environment python")
    assert len(results) > 0
    # The top result should be about Python / virtual environments
    top = results[0]
    assert "content" in top
    assert "score" in top


@pytest.mark.asyncio
async def test_index_single_file(mem, sample_dir: Path):
    n = (await mem.index([sample_dir / "notes.md"])).indexed_chunks
    assert n > 0

    results = await mem.search("list comprehension")
    assert len(results) > 0
