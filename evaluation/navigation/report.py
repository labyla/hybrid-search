"""Recompute the results using the standard library only."""

import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    latency = sorted(r["ms"] for r in rows)
    return {
        "n": len(rows),
        "top1": sum(r["rank"] == 1 for r in rows),
        "top5": sum(bool(r["rank"]) for r in rows),
        "mrr": round(st.mean(1 / r["rank"] if r["rank"] else 0 for r in rows), 4),
        "median_ms": round(st.median(latency), 3),
        "p95_ms": round(latency[math.ceil(0.95 * len(rows)) - 1], 3),
        "mean_hits": round(st.mean(len(r["hits"]) for r in rows), 2),
        "tokens": round(st.mean(r["tokens"] for r in rows), 1),
        "bytes": round(st.mean(r["body"] for r in rows), 1),
    }


def compare(new, old):
    assert [(r["corpus"], r["id"]) for r in new] == [(r["corpus"], r["id"]) for r in old]
    pairs = list(zip(new, old, strict=True))
    diff = [int(bool(x["rank"])) - int(bool(y["rank"])) for x, y in pairs]
    rng = random.Random(401)
    samples = sorted(sum(rng.choices(diff, k=len(pairs))) for _ in range(5000))
    return {
        "gains": [f"{x['corpus']}/{x['id']}" for x, y in pairs if x["rank"] and not y["rank"]],
        "losses": [f"{x['corpus']}/{x['id']}" for x, y in pairs if y["rank"] and not x["rank"]],
        "ci_pp": [round(100 * samples[i] / len(pairs), 2) for i in [125, 4874]],
        "paired_median_ms": round(st.median(x["ms"] - y["ms"] for x, y in pairs), 3),
    }


def main(folder):
    experiments = defaultdict(list)
    setup = []
    for r in map(json.loads, (folder / "runs.jsonl").read_text().splitlines()):
        if "id" not in r:
            setup.append(r)
        else:
            experiments[r["corpus"], r["id"], r["variant"]].append(r)
    assert len(setup) == 10 and len(experiments) == 460 * 4
    result = {"setup": setup, "unstable": 0}
    arms = defaultdict(list)
    for (_, _, variant), records in sorted(experiments.items()):
        assert [r["rep"] for r in records] == [0, 1, 2]
        row = records[0].copy()
        result["unstable"] += int(len({tuple(r["ranks"]) for r in records}) != 1)
        row["rank"] = max(row["ranks"]) if all(row["ranks"]) else 0
        row["ms"] = st.median(r["ms"] for r in records)
        arms[variant].append(row)
    for label, n in [("heldout", 100), ("previous", 360)]:
        subset = {
            arm: [r for r in rows if (r["corpus"] == "heldout") == (label == "heldout")] for arm, rows in arms.items()
        }
        result[label] = {}
        for arm, rows in subset.items():
            assert len(rows) == n
            data = summarize(rows)
            for group in ("kind", "corpus"):
                data[group] = {
                    key: summarize([r for r in rows if r[group] == key]) for key in sorted({r[group] for r in rows})
                }
            if arm != "base":
                data["vs_base"] = compare(rows, subset["base"])
            if arm == "both":
                for ref in ("graph", "adaptive"):
                    data["vs_" + ref] = compare(rows, subset[ref])
            result[label][arm] = data
    return result


if __name__ == "__main__":
    sys.stdout.write(
        json.dumps(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent), indent=2) + "\n"
    )
