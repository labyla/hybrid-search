"""Measure navigation only, including file validation, on generated Python modules."""

import json
import resource
import sys
import time
from pathlib import Path

from hybridsearch import HybridSearch
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex


def run(root, n):
    folder = root / str(n)
    folder.mkdir(parents=True)
    cfg = HybridSearch(folder).settings
    cfg.index_path.mkdir(parents=True)
    hashes = {}

    def change(i, value):
        p = folder / f"m{i}.py"
        p.write_text(f"from m{(i + 1) % n} import f{(i + 1) % n}\ndef f{i}():\n    return f{(i + 1) % n}() + {value}\n")
        hashes[str(p)] = read_source(p)[1]

    for i in range(n):
        change(i, 0)

    def measure(label, graph, cache):
        cpu = time.process_time()
        start = time.perf_counter()
        nav = CodeIndex(cfg, hashes, graph=graph, persistent=cache)
        ms = (time.perf_counter() - start) * 1000
        used = time.process_time() - cpu
        db = cfg.index_path / "navigation-v1.sqlite"
        assert sum(map(len, nav.edges.values())) == n
        sys.stdout.write(
            json.dumps(
                {
                    "n": n,
                    "label": label,
                    "ms": round(ms, 2),
                    "cpu_ms": round(used * 1000, 2),
                    "rss": resource.getrusage(0).ru_maxrss,
                    "db": db.stat().st_size if db.exists() else 0,
                    "reused": nav.reused_files,
                    "links": nav.reused_links,
                }
            )
            + "\n"
        )
        return nav.edges

    for g in [False, True]:
        prefix = "graph" if g else "symbols"
        ref = measure(prefix + "-base", g, False)
        assert measure(prefix + "-build", g, True) == ref
        for _ in range(3):
            assert measure(prefix + "-warm", g, True) == ref
    for k in (1, 10, 100):
        for i in range(k):
            change(i, k)
        assert measure(f"delta-{k}", True, True) == measure(f"full-{k}", True, False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
