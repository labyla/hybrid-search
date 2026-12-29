"""Measure throughput and strict quality under simultaneous real socket requests."""

import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer

from hybridsearch import HybridSearch
from hybridsearch.daemon import request, start

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from lifecycle import released
from quality import fresh

d, t = map(Path, sys.argv[1:])
rows = fresh(t / "new")
tok = Tokenizer.from_file(str(d / "bge/tokenizer.json"))
tok.no_padding()
tok.no_truncation()
expected = {
    r["i"]: r["signature"] for r in map(json.loads, (t / "p3/base.jsonl").read_text().splitlines()) if r["c"] == "new"
}
with HybridSearch(t / "new", model_dir=d / "bge") as e:

    def one(i):
        _, _, q, anchors = rows[i % 100]
        begin = time.perf_counter()
        hits = request(e, "search", query=q, symbols=True, graph=True, adaptive=True, top_k=5)
        return (time.perf_counter() - begin) * 1000, hits, anchors

    for size in (1, 8):
        pid = start(e, 120, False, True, batch_size=size)["pid"]
        try:
            one(0)
            for w in (1, 2, 4, 8):
                old = request(e, "status")
                begin = time.perf_counter()
                with ThreadPoolExecutor(w) as pool:
                    results = list(pool.map(one, range(200)))
                elapsed = time.perf_counter() - begin
                info = request(e, "status")
                ms = sorted(x[0] for x in results)
                ok = tokens = changes = 0
                for i, (_, hits, anchors) in enumerate(results):
                    ok += all(
                        any(
                            h["source"] == p and h["start_line"] <= n <= h["end_line"] and text in h["content"]
                            for h in hits
                        )
                        for p, n, text in anchors
                    )
                    tokens += sum(len(tok.encode(h["content"], add_special_tokens=False).ids) for h in hits)
                    changes += (
                        hashlib.sha256(
                            str([(h["source"], h["start_line"], h["content"]) for h in hits]).encode()
                        ).hexdigest()
                        != expected[i % 100 + 1]
                    )
                sys.stdout.write(
                    json.dumps(
                        {
                            "size": size,
                            "clients": w,
                            "qps": 200 / elapsed,
                            "median": statistics.median(ms),
                            "p95": ms[189],
                            "correct": ok,
                            "tokens": tokens / 200,
                            "changes": changes,
                            "rss": info["rss_bytes"],
                            "cpu_ms": 5 * (info["cpu_seconds"] - old["cpu_seconds"]),
                            "batched": info["batched_queries"] - old["batched_queries"],
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
        finally:
            request(e, "stop")
            released(e, pid)
