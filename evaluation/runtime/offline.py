"""Socket-free control for navigation equivalence. Does not emulate Milvus scores exactly."""

import asyncio
import hashlib
import json
import math
import re
import resource
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from quality import HybridSearch, Tokenizer, cases, fresh

from hybridsearch.core import SearchSession, _embedding_text, _records_for_chunks
from hybridsearch.index_cache import open_cache, prepare_vectors
from hybridsearch.io import read_source
from hybridsearch.symbols import CodeIndex


def words(s):
    return re.findall(r"\w+", s.lower())


class Memory:
    def __init__(self, rows):
        self.v = np.array([r.pop("embedding") for r in rows], dtype="f")
        self.v /= np.maximum(np.linalg.norm(self.v, axis=1, keepdims=True), 1e-8)
        self.rows = rows
        counts = [Counter(words(r["content"])) for r in rows]
        lengths = np.array([sum(c.values()) for c in counts])
        self.weights = {}
        for term in set().union(*counts):
            freq = np.array([c[term] for c in counts])
            self.weights[term] = (
                math.log((len(rows) + 1) / (np.count_nonzero(freq) + 0.5))
                * freq
                * 2.2
                / (freq + 1.2 * (0.25 + 0.75 * lengths / lengths.mean()))
            )

    def at_line(self, source, line):
        return sorted(
            [
                dict(r, score=1.0)
                for r in self.rows
                if r["source"] == source and r["start_line"] <= line <= r["end_line"]
            ],
            key=lambda r: r["chunk_hash"],
        )

    def search(self, v, query_text, top_k):
        scores = Counter()
        for a in (
            np.einsum("ij,j->i", self.v, v),
            sum((self.weights.get(w, 0) for w in words(query_text)), np.zeros(len(self.rows))),
        ):
            for j, i in enumerate(np.argsort(-a, kind="stable")[:top_k]):
                if a[i] > 0:
                    scores[i] += 30.5 / (61 + j)
        return [dict(self.rows[i], score=sc) for i, sc in scores.most_common(top_k)]


async def setup(e, root):
    model, digest = e._model()
    md = e._index.new_metadata(digest, model.dimension)
    chunks = []
    hashes = {}
    for item in e._scan(e.settings.roots).files:
        text, h = read_source(item.path)
        hashes[str(item.path)] = h
        chunks.extend(e._chunks(item.path, text))
    texts = [_embedding_text(c) for c in chunks]
    root.mkdir(exist_ok=True, parents=True)
    with open_cache(root, md) as cache:
        vectors = await prepare_vectors(cache, lambda: model, texts, False)
    store = Memory(_records_for_chunks(chunks, [vectors[t] for t in texts], model.model_name))
    return md, store, hashes


async def run(d, t):
    tok = Tokenizer.from_file(str(d / "bge/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    for c in ["new", "p0", "p1", "p12", "trees", "heldout"]:
        folder = t / c if c == "new" else d / c if c == "heldout" else d / "bge-m3" / c
        rows = fresh(folder) if c == "new" else cases(folder, c)
        with HybridSearch(folder, index_path=t / "offline" / c, model_dir=d / "bge") as e, ExitStack() as stack:
            md, store, hashes = await setup(e, e.settings.index_path if c == "new" else folder / ".hybridsearch/index")
            e.settings.index_path.mkdir(parents=True, exist_ok=True)
            sessions = []
            for persist in [False, True, True]:
                session = SearchSession(e, md, stack)
                session._store = store
                session._graph = CodeIndex(e.settings, hashes, graph=True, persistent=persist)
                sessions.append(session)
            assert sessions[-1]._graph.reused_files
            for i, k, q, a in rows:
                for variant in [0, 2] if i % 2 else [2, 0]:
                    start = time.perf_counter()
                    hits = await sessions[variant].search(
                        q, top_k=5, graph=True, symbols=True, rank_pairs=True, adaptive=True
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
    asyncio.run(run(*map(Path, sys.argv[1:])))
