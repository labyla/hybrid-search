"""Summarize six paired conditions and pool the previous 160 questions."""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from p1.report import compare, metrics  # noqa: E402

labels = ["base", "X", "D", "DX", "R", "XR"]


def load(tree, suite, n):
    lines = (here.parent / suite / "queries.tsv").read_text().splitlines()
    changed = set(json.loads((here / "changed.json").read_text())[suite])
    runs = defaultdict(list)
    records = list(map(json.loads, (here / "raw" / f"{tree}.jsonl").read_text().splitlines()))
    assert len(records) == 4 + 18 * n and records[0]["count"] == n == len(lines)
    assert len(changed) == records[0]["expanded"]
    costs = [r for r in records if "build_ms" in r]
    assert [r["rep"] for r in costs] == [0, 1, 2]
    stats = {**records[0], **{k: round(statistics.median(r[k] for r in costs), 3) for k in ("build_ms", "model_ms")}}
    for r in records:
        if "variant" not in r:
            continue
        kind, query, refs = lines[r["id"] - 1].split("\t")
        assert kind == r["kind"] and len(r["ranks"]) == len(refs.split())
        assert len(r["hits"]) <= 5 and all(0 <= v <= len(r["hits"]) for v in r["ranks"])
        assert r["complete"] == (max(r["ranks"]) if all(r["ranks"]) else 0)
        r["language"] = "ru" if re.search(r"[\u0430-\u044f\u0451]", query.lower()) else "en"
        r["terms"] = "expanded" if r["id"] in changed else "unchanged"
        runs[r["variant"], r["id"]].append(r)
    result = {k: [] for k in labels}
    for k in labels:
        for i in range(1, n + 1):
            trials = runs[k, i]
            assert [r["rep"] for r in trials] == [0, 1, 2]
            result[k].append(
                dict(
                    trials[0],
                    latency=statistics.median(r["ms"] for r in trials),
                    stable=all(r["ranks"] == trials[0]["ranks"] for r in trials),
                )
            )
    return stats, result


def summarize(data):
    groups = ["all", "en", "ru", "expanded", "unchanged", *sorted({r["kind"] for r in data["base"]})]
    result = {
        label: {
            kind: metrics([r for r in cases if kind in ("all", r["kind"], r["language"], r["terms"])])
            for kind in groups
        }
        for label, cases in data.items()
    }
    comparisons = [("base", b) for b in labels[1:]] + [("D", "DX"), ("D", "R"), ("DX", "XR"), ("R", "XR")]
    paired = {f"{b} vs {a}": compare(data[a], data[b]) for a, b in comparisons}
    return {"metrics": result, "paired": paired}


if __name__ == "__main__":
    datasets = {}
    summary = {}
    for name, suite, n in [("new", "p12", 100), ("std", "p1", 100), ("old", "p0", 60)]:
        costs, datasets[name] = load(name, suite, n)
        summary[name] = {"setup": costs, **summarize(datasets[name])}
    summary["previous"] = summarize({k: datasets["std"][k] + datasets["old"][k] for k in labels})
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
