"""One frozen post-implementation sample, all variants on a single Milvus generation."""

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
from quality import fresh  # noqa: E402


async def run(folder, model):
    rows = fresh(folder, here)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    with HybridSearch(folder, model_dir=model) as engine:
        report = await engine.index()
        assert not report.failed_files and engine.status().state == "fresh"
        async with engine.search_session() as session:
            await session.search("warmup", top_k=5, graph=True)
            variants = ["base", "semantic", "caller", "both"]
            rng = random.Random(310)
            for i, kind, q, anchors in rows:
                rng.shuffle(variants)
                for v in variants:
                    start = time.perf_counter()
                    hits = await session.search(
                        q,
                        top_k=5,
                        symbols=True,
                        graph=True,
                        adaptive=True,
                        semantic=v in ("semantic", "both"),
                        caller_context=v in ("caller", "both"),
                    )
                    ms = 1000 * (time.perf_counter() - start)
                    ranks = [
                        next(
                            (
                                j
                                for j, h in enumerate(hits, 1)
                                if h["source"] == p and h["start_line"] <= n <= h["end_line"] and text in h["content"]
                            ),
                            0,
                        )
                        for p, n, text in anchors
                    ]
                    sys.stdout.write(
                        json.dumps(
                            {
                                "v": v,
                                "i": i,
                                "k": kind,
                                "r": ranks,
                                "ms": ms,
                                "rss": resource.getrusage(0).ru_maxrss,
                                "tokens": sum(
                                    len(tok.encode(h["content"], add_special_tokens=False).ids) for h in hits
                                ),
                            }
                        )
                        + "\n"
                    )
                    sys.stdout.flush()


asyncio.run(run(*map(Path, sys.argv[1:])))
