"""Measure real indexes with repeated short file templates and unchanged refreshes."""

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

from lifecycle import released

from hybridsearch import HybridSearch
from hybridsearch.daemon import request, start, status


def bench(root, model, n):
    folder = Path(tempfile.mkdtemp(dir=root))
    (folder / ".hybridsearch.toml").write_text('[indexing]\nextensions=["py"]\n')

    def populate(count, version):
        for i in range(count):
            (folder / f"m{i}.py").write_text(f"def task_{i % 100}(): return {version}\n")

    populate(n, 0)
    with HybridSearch(folder, model_dir=model) as engine:
        info = start(engine, 300, True, True)
        try:

            def query():
                t = time.perf_counter()
                hits = request(engine, "search", query="task_0", symbols=True, graph=True, adaptive=True, top_k=5)
                elapsed = 1000 * (time.perf_counter() - t)
                assert hits and all(Path(h["source"]).read_text().strip() == h["content"].strip() for h in hits)
                return elapsed

            for k in [0, 1, 10, 100]:
                if k:
                    populate(k, k)
                elapsed = query()
                stats = request(engine, "stats")
                assert stats["files"] == stats["chunks"] == n
                warm = [query() for _ in range(10)]
                sys.stdout.write(
                    json.dumps(
                        {
                            "files": n,
                            "changed": k,
                            "query_ms": elapsed,
                            "warm_watch_ms": statistics.median(warm),
                            "stats": stats,
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
        finally:
            if status(engine)["running"]:
                request(engine, "stop")
            released(engine, info["pid"])
        assert engine.status().state == "fresh"


if __name__ == "__main__":
    for count in (100, 1000, 5000):
        bench(Path(sys.argv[1]), Path(sys.argv[2]), count)
