"""Profile isolation, input recipes, bounded inference and paired rank fusion."""

import functools
import operator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from click.testing import CliRunner
from evaluation.profiles.fusion import fuse

from hybridsearch import HybridSearch
from hybridsearch.cli import cli
from hybridsearch.config import settings_for
from hybridsearch.embeddings.onnx import PROFILES, OnnxEmbedding, _token_batches

from .test_embeddings_onnx_inputs import _make
from .test_read_only_missing import FakeEmbeddingProvider


@pytest.mark.parametrize("profile", PROFILES)
def test_settings(profile, tmp_path):
    (tmp_path / ".hybridsearch.toml").write_text(f'[embedding]\nprofile="{profile}"\ntoken_budget=800')
    cfg = settings_for(tmp_path)
    assert (cfg.profile, cfg.model_id, cfg.token_budget) == (profile, PROFILES[profile], 800)


@pytest.mark.parametrize("invalid", ['profile="x"', "profile=3", "token_budget=0", "token_budget=true"])
def test_invalid_settings(invalid, tmp_path):
    (tmp_path / ".hybridsearch.toml").write_text(f"[embedding]\n{invalid}")
    with pytest.raises(ValueError):
        settings_for(tmp_path)


def test_padded_budget_and_oversized_singleton():
    rows = [SimpleNamespace(ids=list(range(n))) for n in (1, 4, 4, 9, 2, 2)]
    batches = list(_token_batches(rows, 8))
    assert [len(b) for b in batches] == [2, 1, 1, 2]
    assert functools.reduce(operator.iadd, batches, []) == rows


@pytest.mark.parametrize("profile", ["jina-code", "e5-small"])
def test_masked_pooling_and_padding(monkeypatch, profile):
    provider, session = _make(True)
    provider._profile = profile
    provider._dense_output = None
    provider._output_names = ["last_hidden_state"]
    seen = []

    def run(_outputs, feed):
        seen.append(feed)
        return [np.array([[[3.0, 0.0], [0.0, 4.0]], [[0.0, 2.0], [99.0, 99.0]]])]

    monkeypatch.setattr(session, "run", run)
    out = provider._infer(
        [SimpleNamespace(ids=[4, 5], attention_mask=[1, 1]), SimpleNamespace(ids=[6], attention_mask=[1])]
    )
    assert out[0] == pytest.approx([0.6, 0.8])
    assert out[1] == pytest.approx([0, 1])
    assert seen[0]["input_ids"].tolist() == [[4, 5], [6, 1]]
    assert seen[0]["attention_mask"].tolist() == [[1, 1], [1, 0]]


@pytest.mark.parametrize("profile", PROFILES)
async def test_profile_prefixes(profile):
    p = object.__new__(OnnxEmbedding)
    p._profile = profile
    p._batch_size = 2
    p._embed_batch = AsyncMock(return_value=[[1.0]])
    await p.embed(["text"])
    p._embed_batch.assert_awaited_with(["passage: text" if profile == "e5-small" else "text"])
    await p.embed_query("find")
    p._embed_batch.assert_awaited_with(["query: find" if profile == "e5-small" else "find"])


async def test_profile_change_separates_cache_even_with_custom_id(tmp_path, monkeypatch):
    cfg = tmp_path / ".hybridsearch.toml"
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in ["tokenizer.json", "model_quantized.onnx"]:
        (weights / name).write_bytes(b"test")
    engine = HybridSearch(tmp_path, model_dir=weights)
    digest = engine._asset_digest()
    cfg.write_text(f'[embedding]\nprofile="e5-small"\nmodel_id="{engine.settings.model_id}"')
    other = HybridSearch(tmp_path, model_dir=weights)
    assert other._asset_digest() != digest
    assert other._index.indexing_settings() != engine._index.indexing_settings()


def test_agent_query_uses_one_search(tmp_path, monkeypatch):
    p = FakeEmbeddingProvider()
    p.embed_query = AsyncMock(return_value=[1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(HybridSearch, "_model", lambda self: (p, "fake"))
    (tmp_path / "a.txt").write_text("empty path")
    args = ["--project", str(tmp_path), "search", "пустой путь", "--english-query"]
    result = CliRunner().invoke(cli, [*args, "empty path", "--refresh", "--json"])
    assert result.exit_code == 0, result.output
    p.embed_query.assert_awaited_once_with("empty path")
    assert CliRunner().invoke(cli, [*args, " "]).exit_code == 2


def test_fusion_uses_ranges_and_content_across_model_ids():
    def hit(path, text, model):
        return {"source": path, "start_line": 1, "end_line": 2, "content": text, "chunk_hash": model + path}

    a = hit("a", "1", "bge")
    b = hit("b", "2", "bge")
    result = fuse([a, b], [hit("b", "2", "e5"), hit("a", "3", "e5")])
    assert [(h["source"], h["content"]) for h in result] == [("b", "2"), ("a", "1"), ("a", "3")]
    assert "score" not in a
