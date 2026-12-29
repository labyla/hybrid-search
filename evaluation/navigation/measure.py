"""Warm paired ablations on one locked generation per corpus."""

import asyncio
import hashlib
import itertools
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from hybridsearch import HybridSearch
from hybridsearch.symbols import CodeIndex

HERE = Path(__file__).resolve().parent
PROFILES = HERE.parent / "profiles"
clock = time.perf_counter
VARIANTS = {"base": (False, False), "adaptive": (True, False), "graph": (False, True), "both": (True, True)}


def cases(folder, corpus):
    held = corpus == "heldout"
    source = HERE if held else HERE.parent / corpus
    meta = json.loads(((HERE if held else PROFILES) / "inputs.json").read_text())[corpus]
    fingerprint = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if (
            path.is_file()
            and ".hybridsearch" not in path.relative_to(folder).parts
            and path.name != ".hybridsearch.toml"
        ):
            fingerprint.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    assert fingerprint.hexdigest() == meta["sources"]
    qfile = source / "queries.tsv"
    assert hashlib.sha256(qfile.read_bytes()).hexdigest() == meta["queries"]
    english = {
        (c, int(i)): en for c, i, en in (row.split("\t") for row in (PROFILES / "english.tsv").read_text().splitlines())
    }
    result = []
    for i, line in enumerate(qfile.read_text().splitlines(), 1):
        kind, q, loc = line.split("\t")
        anchors = []
        for ref in loc.split():
            path, num = ref.split(":")
            text = (folder / path).read_text().splitlines()[int(num) - 1].strip()
            assert text
            anchors.append((str(folder / path), int(num), text))
        result.append((i, kind, english.get((corpus, i), q), anchors))
    return result


def emit(**data):
    sys.stdout.write(json.dumps(data, separators=(",", ":")) + "\n")


async def main(root, corpus):
    folder = root / "heldout" if corpus == "heldout" else root / "bge-m3" / corpus
    queries = cases(folder, corpus)
    tok = Tokenizer.from_file(str(root / "bge/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()

    @lru_cache(maxsize=4096)
    def count(body):
        return len(tok.encode(body, add_special_tokens=False).ids)

    with HybridSearch(folder, model_dir=root / "bge") as engine:
        assert engine.status().state == "fresh"
        async with engine.search_session() as session:
            await session.search("warmup", top_k=5)
            hashes = engine._index.source_hashes(session._metadata)
            for graph in (False, True):
                start = clock()
                index = CodeIndex(engine.settings, hashes, graph=graph)
                elapsed = (clock() - start) * 1000
                emit(
                    corpus=corpus,
                    graph=graph,
                    setup_ms=elapsed,
                    cross=sum(a.source != b.source for pairs in index.edges.values() for a, b in pairs),
                )
                if graph:
                    session._graph = index
                else:
                    session._code = index
            for rep in range(3):
                order = list(itertools.product(queries, VARIANTS))
                random.Random(401 + rep).shuffle(order)
                for (i, kind, q, anchors), variant in order:
                    adaptive, graph = VARIANTS[variant]
                    start = clock()
                    hits = await session.search(
                        q, top_k=5, symbols=True, rank_pairs=True, adaptive=adaptive, graph=graph
                    )
                    elapsed = (clock() - start) * 1000
                    assert len({h["chunk_hash"] for h in hits}) == len(hits) <= 5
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
                    emit(
                        corpus=corpus,
                        id=i,
                        kind=kind,
                        variant=variant,
                        rep=rep,
                        ms=round(elapsed, 4),
                        ranks=ranks,
                        tokens=sum(count(h["content"]) for h in hits),
                        body=sum(len(h["content"].encode()) for h in hits),
                        hits=[
                            [str(Path(h["source"]).relative_to(folder)), h["start_line"], h["end_line"]] for h in hits
                        ],
                    )


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
