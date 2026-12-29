"""Recompute paired results from ranks without Docker or model weights."""

import json
import math
import random
import statistics as stats
import sys
from pathlib import Path

here = Path(__file__).parent
BASE = "base"
labels = [BASE, "P", "A", "E", "AP", "PE", "AE", "APE"]


def metrics(rows):
    latency = sorted(r["latency"] for r in rows)
    n = len(rows)

    def mean(k):
        return round(stats.mean(r[k] for r in rows), 2)

    return {
        "n": n,
        "top1": sum(r["complete"] == 1 for r in rows),
        "top5": sum(bool(r["complete"]) for r in rows),
        "mrr": round(sum(1 / r["complete"] for r in rows if r["complete"]) / n, 4),
        "median_ms": round(stats.median(latency), 3),
        "p95_ms": latency[math.ceil(0.95 * n) - 1],
        "body": mean("body"),
        "tokens": mean("tokens"),
        "json_bytes": mean("wire"),
        "duplicate": mean("duplicate"),
        "unstable": sum(not r["stable"] for r in rows),
    }


def compare(before, after):
    rng = random.Random(277)
    changes = [int(bool(b["complete"])) - int(bool(a["complete"])) for a, b in zip(before, after, strict=True)]
    boot = sorted(100 * sum(rng.choices(changes, k=len(changes))) / len(changes) for _ in range(5000))
    return {
        "gained": [i + 1 for i, d in enumerate(changes) if d > 0],
        "lost": [i + 1 for i, d in enumerate(changes) if d < 0],
        "ci95_pp": [round(boot[i], 2) for i in [124, 4874]] if len(set(changes)) > 1 else None,
        "paired_ms": round(stats.median(b["latency"] - a["latency"] for a, b in zip(before, after, strict=True)), 3),
    }


def summarize(tree, n):
    data = {}
    builds = {}
    for prefix in ("", "a"):
        records = list(map(json.loads, (here / "raw" / f"{prefix}{tree}.jsonl").read_text().splitlines()))
        starts = [r for r in records if "count" in r]
        assert len(starts) == 3 and all(r == starts[0] and r["count"] == n and r["ast"] == bool(prefix) for r in starts)
        costs = [r for r in records if "build_ms" in r]
        assert len(costs) == 3
        builds[prefix or "plain"] = {
            **starts[0],
            **{k: round(stats.median(r[k] for r in costs), 2) for k in ("build_ms", "enrich_ms")},
        }
        runs = [r for r in records if "variant" in r]
        assert len(runs) == 12 * n
        for label in {r["variant"] for r in runs}:
            cases = []
            for i in range(1, n + 1):
                reps = [r for r in runs if r["variant"] == label and r["id"] == i]
                assert [r["rep"] for r in reps] == [0, 1, 2]
                for r in reps:
                    assert len(r["hits"]) <= 5 and r["complete"] == (max(r["ranks"]) if all(r["ranks"]) else 0)
                cases.append(
                    dict(
                        reps[0],
                        latency=stats.median(r["ms"] for r in reps),
                        stable=all(r["ranks"] == reps[0]["ranks"] for r in reps),
                    )
                )
            data[label] = cases
    assert set(data) == set(labels)
    kinds = ["all", *sorted({r["kind"] for r in data[BASE]})]
    result = {
        label: {kind: metrics([r for r in data[label] if kind == "all" or r["kind"] == kind]) for kind in kinds}
        for label in labels
    }
    paired = {label: compare(data[BASE], data[label]) for label in labels[1:]}
    return {"build": builds, "metrics": result, "vs_base": paired}


if __name__ == "__main__":
    sys.stdout.write(json.dumps({name: summarize(name, n) for name, n in [("std", 100), ("old", 60)]}, indent=2) + "\n")
