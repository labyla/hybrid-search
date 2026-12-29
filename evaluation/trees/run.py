"""Run in the copied tree, with the frozen query file mounted alongside this script."""

import asyncio
import hashlib
import itertools
import json
import random
import sys
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from hybridsearch import HybridSearch
from hybridsearch.symbols import CodeIndex

ROOT = Path.cwd()
clock = time.perf_counter
tok = Tokenizer.from_file("/model/tokenizer.json")
tok.no_padding()
tok.no_truncation()


@lru_cache(maxsize=2048)
def tokens(body):
    return len(tok.encode(body, add_special_tokens=False).ids)


def emit(**data):
    sys.stdout.write(json.dumps(data, separators=(",", ":")) + "\n")


def score(hits, targets):
    assert len({h["chunk_hash"] for h in hits}) == len(hits) <= 5
    ranks = []
    for path, line, anchor in targets:
        ranks.append(
            next(
                (
                    i
                    for i, h in enumerate(hits, 1)
                    if h["source"] == path and h["start_line"] <= line <= h["end_line"] and anchor in h["content"]
                ),
                0,
            )
        )
    seen = set()
    repeated = 0
    for hit in hits:
        for line in hit["content"].splitlines():
            if line in seen:
                repeated += len(line.encode())
            seen.add(line)
    return {
        "ranks": ranks,
        "tokens": sum(tokens(h["content"]) for h in hits),
        "complete": max(ranks) if all(ranks) else 0,
        "body": sum(len(h["content"].encode()) for h in hits),
        "duplicate": repeated,
        "wire": len(json.dumps(hits, ensure_ascii=False).encode()),
        "hits": [[str(Path(h["source"]).relative_to(ROOT)), h["start_line"], h["end_line"]] for h in hits],
    }


async def main():
    here = Path(__file__).parent
    qfile = here / "queries.tsv"
    assert (
        hashlib.sha256(qfile.read_bytes()).hexdigest()
        == "23815c1628c9aaaf688c262043463a2622a2d85d75d4fbd3139686efe0dfc3dd"
    )
    manifest = here / "sources.json"
    assert (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        == "fdb6ff52241ebcf7389ac82400802ea92689b50f813ff4bdfb8fd79a425bfba4"
    )
    sources = json.loads(manifest.read_text())
    for name, (_, expected) in sources.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    tasks = []
    for row in qfile.read_text().splitlines():
        kind, query, refs = row.split("\t")
        targets = []
        for ref in refs.split():
            path, num = ref.split(":")
            line = int(num)
            anchor = Path(path).read_text().splitlines()[line - 1].strip()
            assert anchor
            targets.append((str(ROOT / path), line, anchor))
        tasks.append((kind, query, targets))
    engine = HybridSearch(ROOT)
    status = engine.status()
    assert status.state == "fresh" and len(status.unchanged) == 10 and len(tasks) == 100
    structural = engine.settings.tree_sitter
    variants = ["full"] if structural else ["base", "nav"]
    rep = int(sys.argv[1])
    rng = random.Random(277 + rep)
    chunks = engine.stats().indexed_chunks
    async with engine.search_session() as session:
        await session.search("warmup", top_k=5)
        maps = {}
        for label in variants:
            start = clock()
            settings = replace(engine.settings, tree_sitter=label != "base")
            maps[label] = CodeIndex(settings, engine._index.source_hashes(session._metadata))
            emit(variant=label, chunks=chunks, rep=rep, build_ms=(clock() - start) * 1000)
        order = list(itertools.product(range(len(tasks)), variants))
        rng.shuffle(order)
        for i, label in order:
            kind, q, targets = tasks[i]
            session._code = maps[label]
            start = clock()
            hits = await session.search(q, top_k=5, symbols=True, rank_pairs=True)
            ms = (clock() - start) * 1000
            emit(
                id=i + 1,
                kind=kind,
                lang=Path(targets[0][0]).suffix[1:],
                variant=label,
                rep=rep,
                ms=round(ms, 3),
                **score(hits, targets),
            )


if __name__ == "__main__":
    asyncio.run(main())
