"""Recompute paired metrics from ranges and ranks. No model or source files needed."""

import json
import random
import statistics
import sys
from pathlib import Path

here = Path(__file__).parent
rows = list(map(json.loads, (here / "runs.jsonl").read_text().splitlines()))
build = [r["build_ms"] for r in rows if "build_ms" in r]
runs = [r for r in rows if "variant" in r]
assert len(build) == 3 and len(runs) == 2160
rng = random.Random(277)
data = {}
for label in sorted({r["variant"] for r in runs}):
    subset = [r for r in runs if r["variant"] == label]
    cases = {}
    for i in range(1, 61):
        reps = [r for r in subset if r["id"] == i]
        assert sorted(r["rep"] for r in reps) == [0, 1, 2]
        assert all(len(r["hits"]) <= 5 for r in reps)
        cases[i] = dict(
            reps[0],
            latency=statistics.median(r["ms"] for r in reps),
            stable=all(r["ranks"] == reps[0]["ranks"] for r in reps),
        )
    data[label] = cases


def compare(a, b):
    diffs = [int(bool(b[i]["complete"])) - int(bool(a[i]["complete"])) for i in a]
    samples = sorted(sum(rng.choices(diffs, k=len(a))) / len(a) for _ in range(5000))
    return {
        "gained": [i for i in a if b[i]["complete"] and not a[i]["complete"]],
        "lost": [i for i in a if not b[i]["complete"] and a[i]["complete"]],
        "ci95": [round(samples[j], 4) for j in (124, 4874)] if len(set(diffs)) > 1 else None,
        "paired_ms": round(statistics.median(b[i]["latency"] - a[i]["latency"] for i in a), 3),
    }


def metrics(rows):
    n = len(rows)

    def mean(field):
        return round(statistics.mean(r[field] for r in rows), 2)

    return {
        "n": n,
        "top1": sum(r["complete"] == 1 for r in rows),
        "top5": sum(bool(r["complete"]) for r in rows),
        "mrr": round(sum(1 / r["complete"] for r in rows if r["complete"]) / n, 4),
        "median_ms": statistics.median(r["latency"] for r in rows),
        "p95_ms": sorted(r["latency"] for r in rows)[(95 * n - 1) // 100],
        "mean_bytes": mean("body"),
        "json_bytes": mean("wire"),
        "duplicate_bytes": mean("duplicate"),
        "unstable": sum(not r["stable"] for r in rows),
    }


out = {"build_ms": build, "metrics": {}, "paired": {}}
for label, cases in data.items():
    out["metrics"][label] = {
        k: metrics([r for r in cases.values() if k == "all" or r["kind"] == k])
        for k in ("all", "definition", "usage", "test", "behavior", "pair")
    }
    if label != "k5":
        out["paired"][label + " vs k5"] = compare(data["k5"], cases)
for a, b in [("k30", "k30-s"), ("k30-s", "k30-s-l"), ("k5-s", "k5-s-l"), ("k5-s-l", "k30-s-l")]:
    out["paired"][b + " vs " + a] = compare(data[a], data[b])
sys.stdout.write(json.dumps(out, indent=2) + "\n")
