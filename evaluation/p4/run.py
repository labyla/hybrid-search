"""Paired P3 vs four independent flags and all flags in randomized order."""

import asyncio
import json
import random
import resource
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer

from hybridsearch import HybridSearch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "runtime"))
from quality import cases, fresh  # noqa: E402


async def run(d, t, which):
    tok = Tokenizer.from_file(str(d / "bge/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    rng = random.Random(44)
    flags = ["complete_pairs", "functions", "auto", "retry"]
    arms = ["base", *flags, "all"]
    folders = {c: d / "bge-m3" / c for c in ("p0", "p1", "p12", "trees")}
    folders.update(heldout=d / "heldout", new=t / "new", p3=t / "p3/holdout", p4=t / "p4")
    for c, path in folders.items():
        if (c == "p4") != (which == "extra"):
            continue
        rows = fresh(path, here.parent / c) if c in ("p3", "p4") else fresh(path) if c == "new" else cases(path, c)
        with HybridSearch(path, model_dir=d / "bge") as engine:
            assert engine.status().state == "fresh"
            async with engine.search_session() as s:
                await s.search("warmup", top_k=5, graph=True, functions=True)
                for i, k, q, anchors in rows:
                    rng.shuffle(arms)
                    for v in arms:
                        opts = {flag: True for flag in flags if v in (flag, "all")}
                        cpu = time.process_time()
                        start = time.perf_counter()
                        hits = await s.search(
                            q,
                            top_k=5,
                            graph=True,
                            symbols=True,
                            caller_context=True,
                            adaptive=True,
                            semantic=True,
                            **opts,
                        )
                        ms = (time.perf_counter() - start) * 1000
                        cpu = (time.process_time() - cpu) * 1000
                        assert len({h["chunk_hash"] for h in hits}) == len(hits) <= 5
                        ranks = [
                            next(
                                (
                                    j
                                    for j, h in enumerate(hits, 1)
                                    if h["source"] == p
                                    and h["start_line"] <= n <= h["end_line"]
                                    and text in h["content"]
                                ),
                                0,
                            )
                            for p, n, text in anchors
                        ]
                        sys.stdout.write(
                            json.dumps(
                                {
                                    "c": c,
                                    "i": i,
                                    "k": k,
                                    "v": v,
                                    "r": ranks,
                                    "ms": round(ms, 3),
                                    "cpu": round(cpu, 3),
                                    "rss": resource.getrusage(0).ru_maxrss,
                                    "tokens": sum(
                                        len(tok.encode(h["content"], add_special_tokens=False).ids) for h in hits
                                    ),
                                }
                            )
                            + "\n"
                        )
                    sys.stdout.flush()


asyncio.run(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
