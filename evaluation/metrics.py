"""Ranked retrieval metrics shared by the evaluation tools."""

import math


def metrics(ids: list[str], positives: list[str]) -> dict[str, float]:
    gold = set(positives)
    if not gold or len(ids) != len(set(ids)):
        raise ValueError("Metrics require nonempty gold labels and unique candidate IDs")
    hits = [int(cid in gold) for cid in ids[:10]]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
    return {
        "hit_at_1": float(any(hits[:1])),
        "hit_at_5": float(any(hits[:5])),
        "hit_at_10": float(any(hits)),
        "recall_at_1": sum(hits[:1]) / len(gold),
        "recall_at_5": sum(hits[:5]) / len(gold),
        "recall_at_10": sum(hits) / len(gold),
        "mrr_at_10": next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
        "ndcg_at_10": sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal,
    }
