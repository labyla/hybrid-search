"""Measure JSON handler and real model with an in-process test store, excluding socket transport."""

import asyncio
import functools
import hashlib
import json
import operator
import resource
import statistics
import sys
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

from offline import CodeIndex, HybridSearch, SearchSession, fresh, setup

from hybridsearch.daemon import Service


class Capture:
    def write(self, b):
        self.data = json.loads(b)["data"]

    async def drain(self):
        pass

    def close(self):
        pass


def emit(**kw):
    sys.stdout.write(json.dumps({**kw, "rss": resource.getrusage(0).ru_maxrss}) + "\n")
    sys.stdout.flush()


async def run(d, t):
    folder = t / "new"
    expected = {
        r["i"] - 1: r["signature"]
        for r in map(json.loads, (t / "offline.jsonl").read_text().splitlines())
        if r["c"] == "new"
    }
    qs = [row[2] for row in fresh(folder)]
    with HybridSearch(folder, index_path=t / "offline/new", model_dir=d / "bge") as e, ExitStack() as stack:
        md, store, hashes = await setup(e, e.settings.index_path)

        @asynccontextmanager
        async def session(refresh):
            s = SearchSession(e, md, stack)
            s._store = store
            s._graph = CodeIndex(e.settings, hashes, graph=True, persistent=True)
            yield s

        e.search_session = session
        service = Service(e, 2, False, True)

        async def one(i):
            start = time.perf_counter()
            reader = asyncio.StreamReader()
            reader.feed_data(
                json.dumps(
                    {
                        "action": "search",
                        "project": str(folder),
                        "query": qs[i],
                        "graph": True,
                        "symbols": True,
                        "adaptive": True,
                        "top_k": 5,
                    }
                ).encode()
                + b"\n"
            )
            writer = Capture()
            await service.client(reader, writer)
            ms = 1000 * (time.perf_counter() - start)
            assert (
                hashlib.sha256(
                    str([(h["source"], h["start_line"], h["content"]) for h in writer.data]).encode()
                ).hexdigest()
                == expected[i]
            )
            return ms

        async def batch(label, n, w=1):
            cpu = time.process_time()
            start = time.perf_counter()

            async def worker(j):
                return [await one(0 if label == "repeat" else i % 100) for i in range(j, n, w)]

            ms = functools.reduce(operator.iadd, await asyncio.gather(*(worker(j) for j in range(w))), [])
            emit(
                label=label,
                n=n,
                workers=w,
                qps=n / (time.perf_counter() - start),
                cpu_ms=(time.process_time() - cpu) * 1000 / n,
                median=statistics.median(ms),
                p95=sorted(ms)[int(0.95 * n) - 1],
            )

        await one(0)
        if "--options-only" not in sys.argv:
            await batch("warm", 1000)
            await batch("repeat", 1000)
            for w in [1, 2, 4, 8]:
                await batch("clients", 200, w)
        for flag in [False, True, False, True]:
            service.profile = flag
            await batch("profile-" + str(flag), 100)
        await batch("watch-off", 200)
        service.watch = True
        await one(0)
        await batch("watch", 200)
        start = time.perf_counter()
        await service.wait_idle()
        await service.close()
        emit(label="expiry", duration=time.perf_counter() - start)


if __name__ == "__main__":
    asyncio.run(run(*map(Path, sys.argv[1:3])))
