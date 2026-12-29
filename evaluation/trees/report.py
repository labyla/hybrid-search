"""Recompute exact-anchor metrics without loading sources or models."""

import json
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from p1.report import compare, metrics  # noqa: E402

rows = list(map(json.loads, (here / "raw" / "runs.jsonl").read_text().splitlines()))
assert len(rows) == 909
tasks = [s.split("\t") for s in (here / "queries.tsv").read_text().splitlines()]
assert len(tasks) == 100
data = {}
summary = {}
for label in ("base", "nav", "full"):
    subset = [r for r in rows if r["variant"] == label]
    cases = []
    builds = [r for r in subset if "build_ms" in r]
    assert [r["rep"] for r in builds] == [0, 1, 2]
    assert len({r["chunks"] for r in builds}) == 1
    for i, (kind, _query, refs) in enumerate(tasks, 1):
        reps = [r for r in subset if r.get("id") == i]
        assert [r["rep"] for r in reps] == [0, 1, 2]
        for r in reps:
            assert r["kind"] == kind and r["lang"] == refs.split(":")[0].split(".")[-1]
            assert len(r["hits"]) <= 5 and len(r["ranks"]) == len(refs.split())
            for rank, ref in zip(r["ranks"], refs.split(), strict=True):
                if rank:
                    assert 0 < rank <= len(r["hits"])
                    path, start, end = r["hits"][rank - 1]
                    filename, line = ref.split(":")
                    assert path == filename and start <= int(line) <= end
            assert r["complete"] == (max(r["ranks"]) if all(r["ranks"]) else 0)
        cases.append(
            dict(
                reps[0],
                latency=statistics.median(r["ms"] for r in reps),
                stable=all(r["ranks"] == reps[0]["ranks"] for r in reps),
            )
        )
    data[label] = cases
    groups = sorted({r[k] for r in cases for k in ("kind", "lang")})
    summary[label] = {
        "chunks": builds[0]["chunks"],
        "setup_ms": [round(r["build_ms"], 3) for r in builds],
        "metrics": {k: metrics([r for r in cases if k in ("all", r["kind"], r["lang"])]) for k in ["all", *groups]},
    }
summary["paired"] = {
    f"{b} vs {a}": compare(data[a], data[b]) for a, b in [("base", "nav"), ("base", "full"), ("nav", "full")]
}
sys.stdout.write(json.dumps(summary, indent=2) + "\n")
