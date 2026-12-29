"""Conservative result sizing and line-aligned overlap removal."""

from __future__ import annotations

import re
from collections import defaultdict

from .store import SearchHit

_DECLARATION = re.compile(r"\b(?:defin\w*|declar\w*|implementation|implemented|определ\w*|объяв\w*|реализ\w*)\b", re.I)
_PAIR = re.compile(r"\b(?:both|pair|helper|delegate\w*|об[ае]|пару)\b", re.I)  # noqa: RUF001


def compact(hits: list[SearchHit], limit: int) -> list[SearchHit]:
    """Trim overlapping edges only when the file, line numbers and text agree."""
    seen = defaultdict(dict)
    result = []
    for hit in hits:
        lines = hit["content"].split("\n")
        start = hit["start_line"]
        known = seen[hit["source"]]
        if len(lines) == hit["end_line"] - start + 1:
            left, right = 0, len(lines)
            while left < right and known.get(start + left) == lines[left]:
                left += 1
            while right > left and known.get(start + right - 1) == lines[right - 1]:
                right -= 1
            if left == right:
                continue
            if left or right < len(lines):
                body = "\n".join(lines[left:right])
                if not body.strip():
                    continue
                hit = {**hit, "start_line": start + left, "end_line": start + right - 1, "content": body}
            known.update(enumerate(lines, start))
        result.append(hit)
        if len(result) == limit:
            break
    return result


def select_size(query, limit, selected, names, defs, usage, test, paired):
    """Use a short list only when navigation found explicit symbol evidence."""
    if not selected or not names:
        return limit
    unique = len(names) == 1 and len(defs.get(names[0], ())) == 1
    declaration = bool(_DECLARATION.search(query))
    if paired and unique and usage and declaration and len(selected) == 2:
        return min(limit, 2)
    if paired and (usage or _PAIR.search(query)):
        return min(limit, max(len(selected), 3 if unique else 4))
    if unique and not usage and not test and (declaration or query.strip() == names[0]):
        return min(limit, max(len(selected), 1))
    if unique and (test or usage):
        return min(limit, max(len(selected), 3))
    return limit
