"""Fixed batch size four on the same Tree-sitter snapshot and native host."""

import asyncio
import json
import random
import shutil
import sys
import time
from pathlib import Path

from build import build, root_for
from run import grade, tasks
from tokenizers import Tokenizer

from hybridsearch import HybridSearch


async def main(root):
    model = "bge-m3"
    source = root_for(root, model, "trees")
    control_root = root / "control"
    target = root_for(control_root, model, "trees")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".hybridsearch"))
    with (target / ".hybridsearch.toml").open("a") as f:
        f.write("batch_size=4\ntoken_budget=32768\n")
    await build(control_root, model, "trees")
    with HybridSearch(target) as engine:
        tok = Tokenizer.from_file(str(engine.settings.model_dir / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        async with engine.search_session() as session:
            opts = {"top_k": 5, "symbols": True, "rank_pairs": True}
            await session.search("warmup", **opts)
            cases = [x for x in tasks("trees", target) if not x[3]]
            random.Random(277).shuffle(cases)
            for i, _, q, _, anchors in cases:
                start = time.perf_counter()
                hits = await session.search(q, **opts)
                elapsed = time.perf_counter() - start
                for hit in hits:
                    hit["source"] = str(Path(hit["source"]).relative_to(target))
                row = grade(hits, anchors, lambda s: len(tok.encode(s, add_special_tokens=False).ids))
                sys.stdout.write(json.dumps({"id": i, "ms": elapsed * 1000, **row}) + "\n")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
