"""Aggregate paired queries with strict all-anchor retrieval metrics."""

import json
import statistics as st
import sys
from math import ceil
from pathlib import Path

root = Path(__file__).parent / "milvus"


def score(rows):
    ranks = [max(a["r"]) if all(a["r"]) else 0 for a in rows]
    return {
        "n": len(rows),
        "top1": ranks.count(1),
        "any1": sum(1 in a["r"] for a in rows),
        "top5": sum(bool(r) for r in ranks),
        "any5": sum(any(a["r"]) for a in rows),
        "mrr": round(st.mean(1 / r if r else 0 for r in ranks), 4),
        "tokens": round(st.mean(a["tokens"] for a in rows), 2),
        "median": round(st.median(a["ms"] for a in rows), 3),
        "p95": sorted(a["ms"] for a in rows)[ceil(0.95 * len(rows)) - 1],
        "hits": round(st.mean(a["hits"] for a in rows), 3),
        "bytes": round(st.mean(a["bytes"] for a in rows), 2),
        "peak_rss": max(a["rss"] for a in rows),
    }


def read(name):
    rows = list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))
    assert len(rows) == len({(a["c"], a["i"]) for a in rows}) == 560
    return rows


def paired(name):
    initial = read(name)
    repeat = read(name + "2")
    for a, b in zip(initial, repeat, strict=True):
        assert all(a[k] == b[k] for k in ("c", "i", "k", "r", "signature", "tokens"))
    return [
        {**b, "ms": (a["ms"] + b["ms"]) / 2, "rss": max(a["rss"], b["rss"])}
        for a, b in zip(initial, repeat, strict=True)
    ]


before = paired("before")
after = paired("after")
assert [(a["c"], a["i"]) for a in before] == [(a["c"], a["i"]) for a in after]
summary = {}
for label, rows in [("before", before), ("after", after)]:
    summary[label] = {
        "all": score(rows),
        "previous": score(rows[:460]),
        "new": score(rows[460:]),
        "tasks": {k: score([a for a in rows if a["k"] == k]) for k in sorted({a["k"] for a in rows})},
        "sets": {k: score([a for a in rows if a["c"] == k]) for k in sorted({a["c"] for a in rows})},
    }
summary["diff"] = {
    key: sum(a[key] != b[key] for a, b in zip(before, after, strict=True)) for key in ["signature", "r", "tokens"]
}
socket_rows = list(map(json.loads, (root / "socket_quality.jsonl").read_text().splitlines()))
assert len(socket_rows) == 6 and all(not row["mismatch"] for row in socket_rows)
timings = [ms for row in socket_rows for ms in row["ms"]]
assert len(timings) == 560
summary["socket"] = {
    "median": st.median(timings),
    "p95": sorted(timings)[531],
    "files": sum(row["stats"]["files"] for row in socket_rows),
    "chunks": sum(row["stats"]["chunks"] for row in socket_rows),
    "index_bytes": sum(row["stats"]["index_bytes"] for row in socket_rows),
}
load = list(map(json.loads, (root / "load.jsonl").read_text().splitlines()))
assert load[-1]["label"] == "expiry" and not any(r["label"] == "mismatch" or r.get("match") is False for r in load)
summary["load"] = {
    r["label"]: {k: round(r[k], 3) for k in ("n", "median", "p95", "qps", "cpu_ms") if k in r}
    for r in load
    if "median" in r
}
sys.stdout.write(json.dumps(summary, indent=2) + "\n")
