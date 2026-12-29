"""Recompute the machine-readable summary from saved observations, using only stdlib."""

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    times = sorted(r["ms"] for r in rows)
    return {
        "n": len(rows),
        "top1": sum(r["rank"] == 1 for r in rows),
        "top5": sum(bool(r["rank"]) for r in rows),
        "mrr": round(statistics.mean(1 / r["rank"] if r["rank"] else 0 for r in rows), 4),
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[math.ceil(0.95 * len(times)) - 1], 3),
        "tokens": round(statistics.mean(r["tokens"] for r in rows), 1),
        "bytes": round(statistics.mean(r["body"] for r in rows), 1),
    }


def compare(a, b):
    assert [(r["corpus"], r["id"]) for r in a] == [(r["corpus"], r["id"]) for r in b]
    diff = [int(bool(x["rank"])) - int(bool(y["rank"])) for x, y in zip(a, b, strict=True)]
    rng = random.Random(277)
    draws = sorted(sum(rng.choices(diff, k=len(diff))) for _ in range(5000))
    return {
        "won": diff.count(1),
        "lost": diff.count(-1),
        "ci_pp": [round(100 * draws[i] / len(diff), 1) for i in [125, 4874]],
    }


def main(folder):
    builds = list(map(json.loads, (folder / "build.jsonl").read_text().splitlines()))
    assert len({(b["model"], b["corpus"]) for b in builds}) == len(builds) == 12
    report = {"index": {}, "original": {}, "english": {}, "translations": {}}
    for model in sorted({b["model"] for b in builds}):
        rows = [b for b in builds if b["model"] == model]
        batches = [batch for b in rows for batch in b["batches"]]
        assert all(n <= 32 and (n == 1 or n * width <= 1536) for n, width, _ in batches)
        report["index"][model] = {
            "seconds": round(sum(b["seconds"] for b in rows), 3),
            "peak_mib_macos": round(max(b["peak_rss"] for b in rows) / 2**20, 1),
            "chunks": sum(b["chunks"] for b in rows),
            "inputs": sum(n for n, _, _ in batches),
            "truncated": sum(t for _, _, t in batches),
            "max_batch": max(n for n, _, _ in batches),
            "max_tokens": max(n * w for n, w, _ in batches),
            "min_batch": min(n for n, _, _ in batches),
            "calls": len(batches),
        }
    runs = defaultdict(list)
    for line in (folder / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        runs[r["model"], r["corpus"], r["id"], r["english"]].append(r)
    assert len(runs) == 490 * 6
    data = defaultdict(list)
    unstable = 0
    for (model, _, _, _), trial in sorted(runs.items()):
        assert [x["rep"] for x in trial] == [0, 1, 2]
        unstable += int(len({tuple(x["ranks"]) for x in trial}) > 1)
        row = trial[0].copy()
        row["ms"] = statistics.median(x["ms"] for x in trial)
        row["rank"] = max(row["ranks"]) if all(row["ranks"]) else 0
        data[model].append(row)
    report["unstable"] = unstable
    for variant in ["original", "english"]:
        variants = {
            m: [r for r in rows if r["english"] == (variant == "english" and r["ru"])] for m, rows in data.items()
        }
        for name, rows in variants.items():
            assert len(rows) == 360
            out = report[variant][name] = summarize(rows)
            out["vs_bge_same_language"] = compare(rows, variants["bge-m3"])
            out["vs_original_bge"] = compare(rows, [r for r in data["bge-m3"] if not r["english"]])
            for key in ["corpus", "kind", "ru"]:
                out[key] = {str(k): summarize([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
            if variant == "english":
                a = [r for r in rows if r["ru"]]
                b = [r for r in data[name] if r["ru"] and not r["english"]]
                assert len(a) == 130
                report["translations"][name] = {
                    "before": summarize(b),
                    "after": summarize(a),
                    "change": compare(a, b),
                    "by_kind": {
                        k: [summarize([r for r in seq if r["kind"] == k]) for seq in [b, a]]
                        for k in sorted({r["kind"] for r in a})
                    },
                }
    fixed, *hits = map(json.loads, (folder / "control.jsonl").read_text().splitlines())
    adaptive = next(b for b in builds if b["model"] == "bge-m3" and b["corpus"] == "trees")
    main_hits = [r for r in data["bge-m3"] if r["corpus"] == "trees" and not r["english"]]
    report["control"] = {}
    for name, b, questions in [("fixed", fixed, hits), ("adaptive", adaptive, main_hits)]:
        assert len({q["id"] for q in questions}) == 100
        report["control"][name] = {
            "seconds": round(b["seconds"], 3),
            "peak_mib_macos": round(b["peak_rss"] / 2**20, 1),
            "calls": len(b["batches"]),
            "max_padded_tokens": max(n * w for n, w, _ in b["batches"]),
            "top1": sum(all(r == 1 for r in q["ranks"]) for q in questions),
            "top5": sum(all(q["ranks"]) for q in questions),
            "tokens": round(statistics.mean(q["tokens"] for q in questions), 1),
        }
    fixed_ranks = {q["id"]: q["ranks"] for q in hits}
    report["control"]["changed_ranks"] = sum(fixed_ranks[q["id"]] != q["ranks"] for q in main_hits)
    return report


if __name__ == "__main__":
    sys.stdout.write(
        json.dumps(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent), indent=2) + "\n"
    )
