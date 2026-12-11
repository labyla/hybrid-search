"""Check the retained retrieval metric definitions."""

import math

import pytest
from evaluation import metrics as evaluation


def test_multihop_recall_is_fraction_of_gold_not_hit_rate():
    result = evaluation.metrics(["irrelevant", "a", "other"], ["a", "b"])
    assert result["recall_at_1"] == 0
    assert result["recall_at_5"] == 0.5
    assert result["hit_at_1"] == 0
    assert result["hit_at_5"] == 1
    assert result["hit_at_10"] == 1
    assert result["mrr_at_10"] == 0.5
    assert result["ndcg_at_10"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))


def test_absent_positives_are_not_dropped():
    assert all(v == 0 for v in evaluation.metrics(["x", "y"], ["z"]).values())


def test_perfect_ranking_and_top_ten_limit():
    result = evaluation.metrics(["a", "b"], ["a", "b"])
    assert result["ndcg_at_10"] == 1
    assert result["recall_at_10"] == 1
    assert evaluation.metrics([str(i) for i in range(11)], ["10"])["mrr_at_10"] == 0


def test_invalid_candidate_or_gold_sets():
    with pytest.raises(ValueError):
        evaluation.metrics(["a", "a"], ["a"])
    with pytest.raises(ValueError):
        evaluation.metrics(["a"], [])
