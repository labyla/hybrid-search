"""Build independent indexes on disposable copies of the four frozen corpora."""

import asyncio
import json
import resource
import sys
import time
from pathlib import Path

from hybridsearch import HybridSearch
from hybridsearch.embeddings.onnx import OnnxEmbedding

HERE = Path(__file__).resolve().parent
SETS = ("trees", "p0", "p1", "p12")
MODELS = ("bge-m3", "jina-code", "e5-small")


def root_for(root, model, corpus):
    return root / model / corpus


async def build(root, model, corpus):
    folder = root_for(root, model, corpus)
    engine = HybridSearch(folder)
    assert engine.settings.profile == model
    measures = []
    infer = OnnxEmbedding._infer

    def track(self, enc):
        measures.append([len(enc), max(len(e.ids) for e in enc), sum(bool(e.overflowing) for e in enc)])
        return infer(self, enc)

    OnnxEmbedding._infer = track
    start = time.perf_counter()
    report = await engine.index()
    elapsed = time.perf_counter() - start
    assert not report.failed_files and report.indexed_chunks > 0, report
    assert engine.status().state == "fresh"
    meta = engine._index.require()
    info = {
        "model": model,
        "corpus": corpus,
        "seconds": elapsed,
        "chunks": report.indexed_chunks,
        "files": report.indexed_files,
        "model_digest": meta.model_digest,
        "dimension": meta.dimension,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "batches": measures[1:],
    }
    sys.stdout.write(json.dumps(info) + "\n")
    engine.close()


if __name__ == "__main__":
    asyncio.run(build(Path(sys.argv[1]), *sys.argv[2:]))
