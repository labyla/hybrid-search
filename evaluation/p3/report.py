"""Summarize paired quality ablations, including losses."""

import json
import statistics as st
import sys
from math import ceil
from pathlib import Path

root = Path(sys.argv[1])


def read(v):
    return list(map(json.loads, (root / f"{v}.jsonl").read_text().splitlines()))


def score(rows, ref):
    durations = sorted(a["ms"] for a in rows)
    ok = [all(a["r"]) for a in rows]
    previous = [all(a["r"]) for a in ref]
    return {
        "n": len(rows),
        "strict": sum(ok),
        "any": sum(any(a["r"]) for a in rows),
        "first": sum(1 in a["r"] for a in rows),
        "strict_first": sum(all(a["r"]) and max(a["r"]) == 1 for a in rows),
        "mrr": round(st.mean(1 / max(a["r"]) if all(a["r"]) else 0 for a in rows), 4),
        "wins": sum(o and not p for o, p in zip(ok, previous, strict=True)),
        "losses": sum(p and not o for o, p in zip(ok, previous, strict=True)),
        "median": round(st.median(durations), 2),
        "p95": durations[ceil(len(rows) * 0.95) - 1],
        "tokens": round(st.mean(a["tokens"] for a in rows), 1),
        "rss": max(a["rss"] for a in rows),
    }


ref = read("base")
holdout = read("holdout")
assert len(holdout) == 400
control = [a for a in holdout if a["v"] == "base"]
out = {}
for name in ["base", "semantic", "caller", "both"]:
    rows = read(name)
    assert len(rows) == 560
    new = [a for a in holdout if a["v"] == name]
    assert [a["i"] for a in new] == [a["i"] for a in control] == list(range(1, 101))
    assert [(r["c"], r["i"]) for r in rows] == [(r["c"], r["i"]) for r in ref]
    out[name] = {
        "all": score(rows, ref),
        "holdout": score(new, control),
        "holdout_tasks": {
            k: score([a for a in new if a["k"] == k], [a for a in control if a["k"] == k])
            for k in sorted({a["k"] for a in new})
        },
        "extra": score(rows[460:], ref[460:]),
        "old": score(rows[:460], ref[:460]),
        **{
            k: score([a for a in rows if a["k"] == k], [a for a in ref if a["k"] == k])
            for k in sorted({a["k"] for a in rows})
        },
    }
sys.stdout.write(json.dumps(out, indent=2) + "\n")
