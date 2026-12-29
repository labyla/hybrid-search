"""Isolate link reuse and measure diagnostic computation without socket or database."""

import json
import resource
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hybridsearch import HybridSearch
from hybridsearch.daemon import diagnostics
from hybridsearch.graph import resolve
from hybridsearch.io import read_source
from hybridsearch.navigation_cache import NavigationCache
from hybridsearch.symbols import CodeIndex


def run(root):
    e = HybridSearch(root)
    hashes = {str(p): read_source(p)[1] for p in root.glob("*.py")}

    def build():
        return CodeIndex(e.settings, hashes, graph=True, persistent=True)

    nav = build()
    results = {}

    def measure(label, fn, n):
        times = []
        cpu = time.process_time()
        for _ in range(n):
            start = time.perf_counter()
            fn()
            times.append(1000 * (time.perf_counter() - start))
        results[label] = {
            "ms": statistics.median(times),
            "cpu_ms": 1000 * (time.process_time() - cpu) / n,
            "rss": resource.getrusage(0).ru_maxrss,
        }

    def check():
        assert build().edges == nav.edges

    with patch.object(NavigationCache, "resolve", lambda self, modules, hashes: resolve(modules)):
        measure("resolve_again", check, 5)
    measure("reuse_links", check, 5)
    s = SimpleNamespace(
        _metadata=SimpleNamespace(database="test.db"), _store=SimpleNamespace(count=lambda: len(hashes)), _graph=nav
    )
    with patch.object(e._index, "source_hashes", return_value=hashes):
        measure("stats", lambda: diagnostics(e, s), 30)
    sys.stdout.write(json.dumps(results) + "\n")


run(Path(sys.argv[1]))
