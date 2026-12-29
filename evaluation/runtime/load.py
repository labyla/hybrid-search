"""Measure local CLI, client round trips, lifecycle and live updates on disposable projects."""

import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lifecycle import released
from quality import HybridSearch, fresh

from hybridsearch.daemon import request, start, status

d, t = map(Path, sys.argv[1:])
model = d / "bge"
folder = t / "new"
e = HybridSearch(folder, model_dir=model)
queries = [q for _, _, q, _ in fresh(folder)]
params = {"graph": True, "symbols": True, "adaptive": True, "top_k": 5}
clock = time.perf_counter


def emit(label, **kw):
    sys.stdout.write(json.dumps({"label": label, **kw}) + "\n")
    sys.stdout.flush()


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "hybridsearch", "--project", str(folder), "--model-dir", str(model), *args, "--json"]
        )
    )["data"]


def stop(engine):
    info = status(engine)
    if info["running"]:
        request(engine, "stop")
        emit("stop", **released(engine, info["pid"]))


def fingerprint(hits):
    return hashlib.sha256(str([(h["source"], h["start_line"], h["content"]) for h in hits]).encode()).hexdigest()


expected = {
    r["i"] - 1: r["signature"] for r in map(json.loads, (t / "after").read_text().splitlines()) if r["c"] == "new"
}
assert len(expected) == 100


def summarize(label, ms, **kw):
    emit(label, median=statistics.median(ms), p95=sorted(ms)[int(0.95 * len(ms) - 0.0001)], n=len(ms), **kw)


def one(i):
    begin = clock()
    hits = request(e, "search", query=queries[i], **params)
    ms = (clock() - begin) * 1000
    if fingerprint(hits) != expected[i]:
        emit("mismatch", i=i, signature=fingerprint(hits))
    return ms


def batch(name, n, workers=1, repeat=False):
    cpu = status(e)["cpu_seconds"]
    begin = clock()
    with ThreadPoolExecutor(workers) as pool:
        ms = list(pool.map(one, [0 if repeat else i % 100 for i in range(n)]))
    elapsed = clock() - begin
    info = status(e)
    summarize(name, ms, qps=n / elapsed, stats=info, cpu_ms=1000 * (info["cpu_seconds"] - cpu) / n)


assert not status(e)["running"]
cold = []
for i in range(30):
    begin = clock()
    result = cli("search", queries[i], "--graph", "--symbols", "--adaptive", "--top-k", "5")
    cold.append(1000 * (clock() - begin))
    emit("cold_sample", i=i, ms=cold[-1], match=fingerprint(result["hits"]) == expected[i])
summarize("cold", cold, rss=resource.getrusage(-1).ru_maxrss)
for watch, profile in [(False, True), (False, False), (True, True)]:
    try:
        begin = clock()
        info = start(e, 120, watch, profile)
        emit("start", ms=1000 * (clock() - begin), info=info, first=one(0))
        batch(f"watch={watch},profile={profile}", 100)
        if not watch and profile:
            batch("warm", 1000)
            batch("repeat", 1000, repeat=True)
            for w in (1, 2, 4, 8):
                batch(f"clients={w}", 200, w)
            client = []
            for i in range(10):
                begin = clock()
                result = cli("search", queries[i], "--daemon", "--graph", "--symbols", "--adaptive", "--top-k", "5")
                client.append(1000 * (clock() - begin))
                assert fingerprint(result["hits"]) == expected[i]
            summarize("cli_daemon", client)
            for cmd in [("stats", "--performance"), ("doctor",)]:
                begin = clock()
                result = cli(*cmd)
                emit(cmd[0], ms=1000 * (clock() - begin), result=result)
            time.sleep(2)
            emit("idle", info=status(e))
    finally:
        stop(e)
pid = start(e, 2, False, True)["pid"]
one(0)
begin = clock()
while status(e)["running"] and clock() - begin < 6:
    time.sleep(0.1)
assert not status(e)["running"]
emit("expiry", seconds=clock() - begin, **released(e, pid))
