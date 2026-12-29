"""Paired daemon scan comparison on the same three completed scale indexes."""

import json
import statistics
import sys
import time
from pathlib import Path

from lifecycle import released

from hybridsearch import HybridSearch
from hybridsearch.daemon import request, start, status

model, *folders = map(Path, sys.argv[1:])
for root in folders:
    with HybridSearch(root, model_dir=model) as e:
        for watch in [False, True]:
            assert not status(e)["running"]
            pid = start(e, 120, watch, True)["pid"]
            try:
                samples = []
                for i in range(21):
                    begin = time.perf_counter()
                    hits = request(e, "search", query="task_0", symbols=True, graph=True, adaptive=True, top_k=5)
                    ms = 1000 * (time.perf_counter() - begin)
                    assert hits and all(Path(h["source"]).read_text().strip() == h["content"].strip() for h in hits)
                    if i:
                        samples.append(ms)
                    else:
                        initial = status(e)
                stats = request(e, "stats")
                assert stats["refreshes"] == int(watch)
                sys.stdout.write(
                    json.dumps(
                        {
                            "watch": watch,
                            "files": stats["files"],
                            "median": statistics.median(samples),
                            "p95": sorted(samples)[18],
                            "cpu_ms": 1000 * (stats["cpu_seconds"] - initial["cpu_seconds"]) / 20,
                            "rss": stats["rss_bytes"],
                            "samples": samples,
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
            finally:
                request(e, "stop")
                released(e, pid)
