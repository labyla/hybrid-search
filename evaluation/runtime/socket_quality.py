"""Replay all frozen queries over real Unix sockets, including the five earlier corpora."""

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from lifecycle import released
from quality import HybridSearch, cases, fresh

from hybridsearch.daemon import request, start, status

d, t = map(Path, sys.argv[1:])
expected = {(r["c"], r["i"]): r["signature"] for r in map(json.loads, (t / "after").read_text().splitlines())}
assert len(expected) == 560
for c in ["p0", "p1", "p12", "trees", "heldout", "new"]:
    folder = t / c if c == "new" else d / c if c == "heldout" else d / "bge-m3" / c
    rows = fresh(folder) if c == "new" else cases(folder, c)
    with HybridSearch(folder, model_dir=d / "bge") as e:
        assert not status(e)["running"]
        info = start(e, 120, False, True)
        try:
            params = {"graph": True, "adaptive": True, "symbols": True, "top_k": 5}
            begin = time.perf_counter()
            request(e, "search", query="warmup", **params)
            first = 1000 * (time.perf_counter() - begin)
            ms = []
            bad = []
            for i, _, q, _ in rows:
                begin = time.perf_counter()
                hits = request(e, "search", query=q, **params)
                ms.append(round(1000 * (time.perf_counter() - begin), 3))
                if (
                    hashlib.sha256(
                        str([(h["source"], h["start_line"], h["content"]) for h in hits]).encode()
                    ).hexdigest()
                    != expected[c, i]
                ):
                    bad.append(i)
            stats = request(e, "stats")
        finally:
            request(e, "stop")
            shutdown = released(e, info["pid"])
        sys.stdout.write(
            json.dumps(
                {
                    "corpus": c,
                    "first_ms": first,
                    "ms": ms,
                    "median": statistics.median(ms),
                    "mismatch": bad,
                    "stats": stats,
                    "stop": shutdown,
                }
            )
            + "\n"
        )
        sys.stdout.flush()
