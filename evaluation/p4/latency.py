"""Measure setup and peak RSS in a fresh process per configuration, same frozen corpus."""

import asyncio
import json
import resource
import sys
import time
from pathlib import Path

from hybridsearch import HybridSearch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "runtime"))
from quality import fresh  # noqa: E402


async def run(folder, model, variant):
    flags = ["complete_pairs", "functions", "auto", "retry"]
    opts = {k: True for k in flags if variant in (k, "all")}
    rows = fresh(folder, here)
    with HybridSearch(folder, model_dir=model) as engine:
        async with engine.search_session() as session:
            await session.search("warmup")
            t = time.perf_counter()
            await session.search("warmup", graph=True, **opts)
            setup = 1000 * (time.perf_counter() - t)
            times = []
            cpu = time.process_time()
            for _, _, q, _ in rows:
                t = time.perf_counter()
                await session.search(
                    q, top_k=5, graph=True, symbols=True, caller_context=True, adaptive=True, semantic=True, **opts
                )
                times.append(1000 * (time.perf_counter() - t))
            sys.stdout.write(
                json.dumps(
                    {
                        "v": variant,
                        "setup_ms": setup,
                        "median_ms": sum(sorted(times)[99:101]) / 2,
                        "p95_ms": sorted(times)[189],
                        "cpu_ms": (time.process_time() - cpu) * 5,
                        "peak_rss": resource.getrusage(0).ru_maxrss,
                    }
                )
                + "\n"
            )


asyncio.run(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
