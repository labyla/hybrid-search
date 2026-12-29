"""Optional hybrid reranking for descriptive questions."""

import re
from collections import Counter
from functools import lru_cache
from math import log
from pathlib import Path

_SKIP = {
    "the",
    "this",
    "what",
    "how",
    "where",
    "which",
    "why",
    "when",
    "does",
    "are",
    "from",
    "into",
    "with",
    "that",
    "for",
    "and",
    "can",
    "should",
    "code",
    "function",
    "method",
    "return",
    "using",
    "value",
    "values",
    "will",
}


def concepts(text):
    words = re.findall(r"[^\W_]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).lower())
    return frozenset(re.sub(r"(?<=....)(?:ing|ed|es|s)$", "", w) for w in words if len(w) > 2 and w not in _SKIP)


def descriptive(query):
    return len(concepts(query)) >= 3 and not re.search(
        r"\b(?:definition|defined|declare\w*|calls?|usage|caller|test|определен\w*|вызыв\w*)\b", query, re.I
    )


@lru_cache(maxsize=1024)
def _passage(text):
    lines = tuple(concepts(line) for line in text.splitlines())
    return frozenset().union(*lines), lines


def rerank(query, primary, expanded):
    """Keep the leading hybrid evidence, then compare the tail with deeper candidates."""
    seen = {h["chunk_hash"] for h in primary}
    hits = [*primary, *(h for h in expanded if h["chunk_hash"] not in seen)]
    keep = max(0, len(primary) - 2)
    terms = concepts(query)
    docs = [terms & _passage(h["content"])[0] for h in hits]
    freq = Counter(w for words in docs for w in words)
    weight = {w: log((len(hits) + 1) / (freq[w] + 1)) + 0.5 for w in terms}

    def score(i):
        hit = hits[i]
        overlap = docs[i]
        path = terms & concepts(Path(hit["source"]).stem)
        local = max((len(terms & line) for line in _passage(hit["content"])[1]), default=0)
        return 6 / (i + 2) + sum(weight[w] for w in sorted(overlap)) * 0.55 + len(path) + 0.4 * local

    tail = sorted(range(keep, len(hits)), key=score, reverse=True)
    return [*hits[:keep], *(hits[i] for i in tail[: len(primary) - keep])]
