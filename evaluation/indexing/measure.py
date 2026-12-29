"""Run once per revision in an isolated container with a mounted model."""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

from hybridsearch import HybridSearch


async def run(root):
    os.environ.pop("HYBRIDSEARCH_INDEX_PATH", None)
    os.environ["HYBRIDSEARCH_MODEL_DIR"] = "/model"
    for i in range(32):
        (root / f"{i:02}.txt").write_text(
            f"record {i} " + "check source path and import dependencies " * (1 + i % 8 * 3)
        )
    engine = HybridSearch(root)
    provider, _ = engine._model()
    batches = []
    embed = provider.embed

    async def record(texts):
        batches.append(len(texts))
        return await embed(texts)

    provider.embed = record
    chunks = engine._chunks
    parsed = []

    def count(*args, **kwargs):
        parsed.append(1)
        return chunks(*args, **kwargs)

    engine._chunks = count
    for stage in ("initial", "unchanged", "rename", "edit", "copy"):
        if stage == "rename":
            for path in root.glob("*.txt"):
                path.rename(root / ("new" + path.name))
        if stage == "edit":
            (root / "new00.txt").write_text("changed source record")
        if stage == "copy":
            (root / "copy.txt").write_bytes((root / "new01.txt").read_bytes())
        batches.clear()
        parsed.clear()
        start = time.perf_counter()
        report = await engine.index()
        elapsed = time.perf_counter() - start
        parse_count = len(parsed)
        assert not report.failed_files and engine.status().state == "fresh"
        print(  # noqa: T201
            json.dumps(
                {
                    "stage": stage,
                    "seconds": round(elapsed, 4),
                    "vectors": sum(batches),
                    "calls": len(batches),
                    "chunks": report.indexed_chunks,
                    "parsed": parse_count,
                }
            ),
            flush=True,
        )


with tempfile.TemporaryDirectory() as folder:
    asyncio.run(run(Path(folder)))
