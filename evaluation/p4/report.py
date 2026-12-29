"""Recompute paired metrics from JSONL logs."""

import json
import statistics as st
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path


def report(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["c"], row["i"])
        assert key not in groups[row["v"]]
        groups[row["v"]][key] = row
    base = groups["base"]
    output = {}
    for v, group in groups.items():
        assert group.keys() == base.keys()
        output[v] = {}
        for k in ["all", *sorted({r["k"] for r in rows})]:
            data = [r for r in group.values() if k == "all" or r["k"] == k]
            changes = [int(all(r["r"])) - int(all(base[r["c"], r["i"]]["r"])) for r in data]
            output[v][k] = {
                "n": len(data),
                "top5": sum(all(r["r"]) for r in data),
                "any5": sum(any(r["r"]) for r in data),
                "any1": sum(1 in r["r"] for r in data),
                "wins": changes.count(1),
                "losses": changes.count(-1),
                "mrr": round(st.mean(1 / max(r["r"]) if all(r["r"]) else 0 for r in data), 4),
                "tokens": round(st.mean(r["tokens"] for r in data), 1),
                "median_ms": round(st.median(r["ms"] for r in data), 2),
                "p95_ms": sorted(r["ms"] for r in data)[ceil(0.95 * len(data)) - 1],
                "mean_cpu_ms": round(st.mean(r["cpu"] for r in data), 2),
            }
    return output


if __name__ == "__main__":
    root = Path(__file__).parent
    old = list(map(json.loads, (root / "old.jsonl").read_text().splitlines()))
    new = list(map(json.loads, (root / "new.jsonl").read_text().splitlines()))
    assert len(old) == 3960 and len(new) == 1200
    sys.stdout.write(
        json.dumps(
            {
                "previous": report(old),
                "original560": report([r for r in old if r["c"] != "p3"]),
                "new": report(new),
                "overall": report(old + new),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
