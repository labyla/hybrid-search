"""Run once per source tree. Pass directory with previous indexes and new corpus."""

import asyncio
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer

from hybridsearch import HybridSearch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "navigation"))
from measure import cases  # noqa: E402


def fresh(folder, source=here):
    for line in (source / "sources.txt").read_text().splitlines():
        f, d = line.split()
        assert hashlib.sha256((folder / f).read_bytes()).hexdigest() == d
    result = []
    for i, row in enumerate((source / "queries.tsv").read_text().splitlines(), 1):
        kind, q, loc = row.split("\t")
        anchors = []
        for ref in loc.split():
            f, n = ref.split(":")
            anchors.append((str(folder / f), int(n), (folder / f).read_text().splitlines()[int(n) - 1].strip()))
        result.append((i, kind, q, anchors))
    return result


async def run(d, t, variant="base"):
    options = {"semantic": variant in ("semantic", "both"), "caller_context": variant in ("caller", "both")}
    tok = Tokenizer.from_file(str(d / "bge/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    for c in ["p0", "p1", "p12", "trees", "heldout", "new"]:
        folder = t / c if c == "new" else d / c if c == "heldout" else d / "bge-m3" / c
        rows = fresh(folder) if c == "new" else cases(folder, c)
        with HybridSearch(folder, model_dir=d / "bge") as e:
            assert e.status().state == "fresh"
            async with e.search_session() as s:
                await s.search("warmup", top_k=5, graph=True, symbols=True, adaptive=True)
                for i, k, q, a in rows:
                    start = time.perf_counter()
                    hits = await s.search(
                        q, top_k=5, graph=True, symbols=True, rank_pairs=True, adaptive=True, **options
                    )
                    ms = (time.perf_counter() - start) * 1000
                    ranks = [
                        next(
                            (
                                j
                                for j, h in enumerate(hits, 1)
                                if h["source"] == p and h["start_line"] <= n <= h["end_line"] and text in h["content"]
                            ),
                            0,
                        )
                        for p, n, text in a
                    ]
                    sys.stdout.write(
                        json.dumps(
                            {
                                "c": c,
                                "i": i,
                                "k": k,
                                "v": variant,
                                "r": ranks,
                                "hits": len(hits),
                                "bytes": sum(len(h["content"].encode()) for h in hits),
                                "ms": round(ms, 3),
                                "tokens": sum(
                                    len(tok.encode(h["content"], add_special_tokens=False).ids) for h in hits
                                ),
                                "rss": resource.getrusage(0).ru_maxrss,
                                "signature": hashlib.sha256(
                                    str([(h["source"], h["start_line"], h["content"]) for h in hits]).encode()
                                ).hexdigest(),
                            }
                        )
                        + "\n"
                    )
                    sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(run(*map(Path, sys.argv[1:3]), *sys.argv[3:]))
