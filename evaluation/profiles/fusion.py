"""Pairwise reciprocal rank fusion over two aligned copies of one corpus."""

import hashlib


def fuse(first, second, limit=5):
    scores = {}
    hits = {}
    for results in (first, second):
        seen = set()
        for rank, h in enumerate(results, 1):
            key = (h["source"], h["start_line"], h["end_line"], hashlib.sha256(h["content"].encode()).digest())
            if key in seen:
                continue
            seen.add(key)
            hits.setdefault(key, h)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return [dict(hits[k], score=scores[k]) for k in sorted(scores, key=scores.get, reverse=True)[:limit]]
