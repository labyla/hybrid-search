"""Optional hybrid strategies. All extra results must be real rows of the locked generation."""

from __future__ import annotations

import re
from collections import defaultdict
from math import log
from pathlib import Path

from .relevance import concepts, descriptive

_PAIR = re.compile(
    r"\b(?:both|pair|helper|delegate\w*|calls?|caller|invok\w*|uses?|usage|вызыв\w*|вызов\w*|пару)\b", re.I
)
_LOOKUP = re.compile(r"\b(?:definition|defined|declare\w*|tests?|implementation|определен\w*|тест\w*)\b", re.I)


def intent(query):
    if _PAIR.search(query):
        return "relation"
    if _LOOKUP.search(query) or len(query.split()) == 1:
        return "lookup"
    if re.search(r'["\x60].+["\x60]', query):
        return "literal"
    return "behavior" if descriptive(query) else "lookup"


def merge(hits, extras, limit, keep):
    result = []
    seen = set()
    for hit in [*hits[:keep], *extras, *hits[keep:]]:
        if hit["chunk_hash"] not in seen:
            result.append(hit)
            seen.add(hit["chunk_hash"])
        if len(result) == limit:
            break
    return result


def complete(code, store, query, hits, limit):
    if limit < 2 or not hits:
        return hits
    terms = concepts(query)
    words = set(re.findall(r"[\w$]+", query))
    candidates = {}
    for hit in hits:
        for index in (code.edges, code.reverse):
            for edge in index.get(hit["source"], ()):
                candidates[edge] = None
    best = None
    for call, target in candidates:
        present = [next((i for i, h in enumerate(hits) if site.inside(h)), None) for site in (call, target)]
        if present == [None, None]:
            continue
        owner = code.owners.get((call, target)) or next(
            (name for _, a, b, name in code.local_owners.get(call.source, ()) if a <= call.line <= b), ""
        )
        overlap = concepts(target.name) & terms
        exact = target.name in words or call.name in words
        named = bool(owner and owner in words)
        if not (exact or overlap or named):
            continue
        score = (
            4 * exact
            + 5 * named
            + 2 * len(overlap)
            + len(concepts(owner) & terms)
            + sum(1 / (i + 1) for i in present if i is not None)
        )
        if best is None or score > best[0]:
            best = (score, present, (call, target))
    if not best or None not in best[1]:
        return hits
    _, positions, pair = best
    missing = positions.index(None)
    site = pair[missing]
    other = hits[positions[1 - missing]]
    match = next((h for h in store.at_line(site.source, site.line) if site.inside(h)), None)
    if not match:
        return hits
    return merge(hits, [other, match], limit, min(len(hits), limit - 2))


class Functions:
    """Sparse per-routine index. Resolve a matching line back to its original chunk."""

    def __init__(self):
        self.rows = []
        self.postings = defaultdict(list)

    def add(self, path, text, spans):
        lines = text.splitlines()
        for start, end in spans:
            if not (1 <= start <= end <= len(lines)):
                continue
            body = [concepts(line) for line in lines[start - 1 : end]]
            terms = frozenset().union(*body)
            if not terms:
                continue
            idx = len(self.rows)
            self.rows.append((str(path), start, body))
            for term in terms:
                self.postings[term].append(idx)

    def enrich(self, query, hits, store, limit):
        terms = concepts(query)
        scores = defaultdict(float)
        sources = {h["source"] for h in hits}
        weight = {}
        for word in sorted(terms):
            ids = self.postings.get(word, ())
            weight[word] = log((len(self.rows) + 1) / (len(ids) + 1)) + 1
            for i in ids:
                scores[i] += weight[word]

        def score(i):
            path, _, lines = self.rows[i]
            return (
                scores[i] + 2 * len(lines[0] & terms) + 2 * len(concepts(Path(path).stem) & terms) + (path in sources)
            )

        for i in sorted(scores, key=score, reverse=True)[:3]:
            path, start, lines = self.rows[i]
            if len(terms & frozenset().union(*lines)) < 2:
                continue

            def relevance(j, lines=lines):
                return sum(weight[w] for w in sorted(terms & lines[j]))

            offset = max(range(len(lines)), key=relevance)
            line = start + offset
            if any(h["source"] == path and h["start_line"] <= line <= h["end_line"] for h in hits):
                return hits
            matches = store.at_line(path, line)
            if matches:
                return merge(hits, matches[:1], limit, max(0, limit - 1))
        return hits


def retry_dense(store, embedding, query, hits, limit):
    terms = concepts(query)
    if not terms or not hits or limit < 2:
        return hits

    def coverage(h):
        return len(terms & concepts(h["content"]))

    if max(map(coverage, hits)) >= max(2, len(terms) * 0.6):
        return hits
    deeper = store.search_dense(embedding, top_k=min(40, limit * 5))
    if not deeper:
        return hits
    candidate = max(deeper, key=coverage)
    if coverage(candidate) <= max(map(coverage, hits)):
        return hits
    return merge(hits, [candidate], limit, limit - 1)
