"""Warm full-stack retrieval and paired fusion over the four frozen datasets."""

import asyncio
import hashlib
import itertools
import json
import random
import re
import sys
import time
from contextlib import AsyncExitStack
from functools import lru_cache
from pathlib import Path

from build import HERE, MODELS, SETS, root_for
from fusion import fuse
from tokenizers import Tokenizer

from hybridsearch import HybridSearch

clock = time.perf_counter


def tasks(corpus, folder):
    frozen = json.loads((HERE / "inputs.json").read_text())[corpus]
    assert hashlib.sha256((HERE.parent / corpus / "queries.tsv").read_bytes()).hexdigest() == frozen["queries"]
    fingerprint = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if (
            path.is_file()
            and ".hybridsearch" not in path.relative_to(folder).parts
            and path.name != ".hybridsearch.toml"
        ):
            fingerprint.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    assert fingerprint.hexdigest() == frozen["sources"], corpus
    translations = {}
    for line in (HERE / "english.tsv").read_text().splitlines():
        key, i, text = line.split("\t")
        if key == corpus:
            translations[int(i)] = text
    cases = []
    for i, line in enumerate((HERE.parent / corpus / "queries.tsv").read_text().splitlines(), 1):
        kind, q, refs = line.split("\t")
        anchors = []
        for ref in refs.split():
            path, num = ref.split(":")
            n = int(num)
            text = (folder / path).read_text().splitlines()[n - 1].strip()
            assert text
            anchors.append((path, n, text))
        assert bool(re.search("[\u0430-\u044f\u0451]", q, re.I)) == (i in translations)
        cases.append((i, kind, q, None, anchors))
        if i in translations:
            cases.append((i, kind, q, translations[i], anchors))
    return cases


def grade(hits, anchors, tokens):
    ranks = []
    for path, line, anchor in anchors:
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
    return {
        "ranks": ranks,
        "tokens": sum(tokens(h["content"]) for h in hits),
        "body": sum(len(h["content"].encode()) for h in hits),
        "hits": [[h["source"], h["start_line"], h["end_line"]] for h in hits],
    }


async def main(root, corpus):
    opts = {"top_k": 5, "symbols": True, "rank_pairs": True}
    async with AsyncExitStack() as stack:
        sessions = {}
        folders = {}
        digests = None
        for model in MODELS:
            folder = root_for(root, model, corpus)
            folders[model] = folder
            engine = stack.enter_context(HybridSearch(folder))
            assert engine.settings.profile == model and engine.status().state == "fresh"
            current = {
                str(Path(k).relative_to(folder)): v
                for k, v in engine._index.source_hashes(engine._index.require()).items()
            }
            assert digests is None or current == digests
            digests = current
            if model == "bge-m3":
                tok = Tokenizer.from_file(str(engine.settings.model_dir / "tokenizer.json"))
                tok.no_padding()
                tok.no_truncation()
            sessions[model] = await stack.enter_async_context(engine.search_session())
            await sessions[model].search("warmup", **opts)

        @lru_cache(maxsize=4096)
        def tokens(text):
            return len(tok.encode(text, add_special_tokens=False).ids)

        cases = tasks(corpus, folders["bge-m3"])
        for rep in range(3):
            rng = random.Random(277 + rep)
            rng.shuffle(cases)
            for i, kind, q, en, anchors in cases:
                models = list(MODELS)
                rng.shuffle(models)
                elapsed = {}
                results = {}
                for model in models:
                    start = clock()
                    hits = await sessions[model].search(q, english_query=en, **opts)
                    elapsed[model] = (clock() - start) * 1000
                    results[model] = [dict(h, source=str(Path(h["source"]).relative_to(folders[model]))) for h in hits]
                for a, b in itertools.combinations(MODELS, 2):
                    name = a + "+" + b
                    start = clock()
                    results[name] = fuse(results[a], results[b])
                    elapsed[name] = elapsed[a] + elapsed[b] + (clock() - start) * 1000
                for name, hits in results.items():
                    data = grade(hits, anchors, tokens)
                    row = dict(
                        corpus=corpus,
                        id=i,
                        kind=kind,
                        ru=bool(re.search("[\u0430-\u044f\u0451]", q, re.I)),
                        english=en is not None,
                        model=name,
                        rep=rep,
                        ms=round(elapsed[name], 4),
                        **data,
                    )
                    sys.stdout.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    assert sys.argv[2] in SETS
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
