"""Measure local HybridSearch latency and retrieval quality with prepared ONNX weights."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import onnxruntime
from upstream_baseline import measurement, quality, require_ip_block, sha256

from hybridsearch import HybridSearch
from hybridsearch.store import MilvusStore


def cli_timings(project: Path, model: Path, index: Path, queries: list[str], *, batch_cli: bool) -> dict:
    cli = [
        sys.executable,
        "-B",
        "-m",
        "hybridsearch",
        "--project",
        str(project),
        "--model-dir",
        str(model),
        "--index-path",
        str(index),
    ]
    commands = {
        "cold_cli_help": (5, ["--help"]),
        "cold_cli_hybrid_search": (3, ["search", queries[0], "--top-k", "10", "--json"]),
    }
    report = {}
    for label, (repeats, args) in commands.items():
        times = []
        for _ in range(repeats):
            start = perf_counter()
            result = subprocess.run([*cli, *args], cwd=project, capture_output=True, timeout=120, check=True)
            times.append(perf_counter() - start)
            if label == "cold_cli_hybrid_search" and not json.loads(result.stdout)["data"]["hits"]:
                raise RuntimeError("CLI benchmark returned no search results.")
        report[label] = measurement(times)
    if batch_cli:
        expected = []
        start = perf_counter()
        for query in queries:
            result = subprocess.run(
                [*cli, "search", query, "--json"], cwd=project, capture_output=True, timeout=120, check=True
            )
            expected.append({"query": query, "hits": json.loads(result.stdout)["data"]["hits"]})
        report["separate_cli_hybrid_searches_for_corpus"] = measurement([perf_counter() - start])

        batch_input = json.dumps(queries, ensure_ascii=False).encode("utf-8")
        times = []
        for _ in range(3):
            start = perf_counter()
            result = subprocess.run(
                [*cli, "search-batch", "--input", "-"],
                cwd=project,
                input=batch_input,
                capture_output=True,
                timeout=120,
                check=True,
            )
            times.append(perf_counter() - start)
            if json.loads(result.stdout) != {
                "schema_version": 1,
                "status": "ok",
                "data": {"mode": "hybrid", "results": expected},
            }:
                raise RuntimeError("Batch search differs from individual CLI requests.")
        report["batch_cli_hybrid_searches_for_corpus"] = measurement(times)
    return report


async def benchmark(args, project: Path) -> dict:
    index = project / ".hybridsearch" / "index"
    model_dir = args.model_dir.resolve(strict=True)
    corpus = args.corpus.resolve(strict=True)
    queries = json.loads((corpus / "queries.json").read_text())
    (project / ".hybridsearch.toml").write_text(
        f"[embedding]\nmodel_id = {json.dumps(args.model_id)}\nmodel_file = {json.dumps(args.model_file)}\n",
        encoding="utf-8",
    )
    timed = defaultdict(list)
    session = onnxruntime.InferenceSession

    def time_session(*args, **kwargs):
        start = perf_counter()
        result = session(*args, **kwargs)
        timed["onnx_session_load"].append(perf_counter() - start)
        return result

    with HybridSearch(project, index_path=index, model_dir=model_dir, roots=[corpus]) as engine:
        with patch.object(onnxruntime, "InferenceSession", time_session):
            start = perf_counter()
            first = await engine.index()
            timed["initial_index"].append(perf_counter() - start)
        start = perf_counter()
        second = await engine.index()
        timed["unchanged_index"].append(perf_counter() - start)
        if first.failed_files or second.failed_files or second.indexed_chunks:
            raise RuntimeError(f"Unexpected indexing reports: {first}, {second}")
        embedder, _ = engine._model()
        with engine._index.locked(), engine._open_store(engine._index.require()) as store:
            records = [
                {**row, "id": row["chunk_hash"], "source": Path(row["source"]).relative_to(corpus).as_posix()}
                for row in store.query()
            ]
            ranks = {}
            for query in queries:
                text = query["text"]
                (vector,) = await embedder.embed([text])
                hits = {
                    "dense": store.search_dense(vector, top_k=10),
                    "bm25": store.search_bm25(text, top_k=10),
                    "hybrid": store.search(vector, query_text=text, top_k=10),
                }
                ranks[query["id"]] = {
                    mode: [[row["chunk_hash"], row["score"]] for row in rows] for mode, rows in hits.items()
                }

        embed = embedder.embed
        store_search = MilvusStore.search

        async def time_embedding(*args, **kwargs):
            start = perf_counter()
            result = await embed(*args, **kwargs)
            timed["query_embedding"].append(perf_counter() - start)
            return result

        def time_store(*args, **kwargs):
            start = perf_counter()
            result = store_search(*args, **kwargs)
            timed["milvus_lite_hybrid_search"].append(perf_counter() - start)
            return result

        with patch.object(embedder, "embed", time_embedding), patch.object(MilvusStore, "search", time_store):
            for query in queries:
                start = perf_counter()
                await engine.search(query["text"])
                timed["warm_python_api_hybrid_search"].append(perf_counter() - start)

        async with engine.search_session() as search_session:
            # The first call opens Lite and primes the query path.
            await search_session.search(queries[0]["text"])
            for query in queries:
                start = perf_counter()
                await search_session.search(query["text"])
                timed["warm_python_search_session_hybrid_search"].append(perf_counter() - start)

    performance = {key: measurement(values) for key, values in timed.items()}
    performance["rss"] = {
        "python_process_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "milvus_lite_child_peak_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    performance["database_bytes"] = sum(path.stat().st_size for path in index.glob("index-*.db"))
    performance.update(
        cli_timings(project, model_dir, index, [query["text"] for query in queries], batch_cli=args.batch_cli)
    )
    return {
        "schema_version": 1,
        "environment": {
            "architecture": platform.machine(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "dependencies": {
                package: version(package)
                for package in ("hybridsearch", "milvus-lite", "pymilvus", "onnxruntime", "tokenizers")
            },
            "external_ip_blocked": True,
        },
        "model": {
            "id": args.model_id,
            "revision": args.model_revision,
            "dimension": embedder.dimension,
            "files": {
                path.relative_to(model_dir).as_posix(): {"sha256": sha256(path), "bytes": path.stat().st_size}
                for path in sorted(model_dir.rglob("*"))
                if path.is_file()
            },
        },
        "corpus": {
            path.relative_to(corpus).as_posix(): sha256(path) for path in sorted(corpus.rglob("*")) if path.is_file()
        },
        "chunks": len(records),
        "metrics": quality(records, queries, {"10": ranks}),
        "performance": performance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-file", default="model_quantized.onnx")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-cli", action="store_true", help="Compare a CLI batch with individual requests.")
    args = parser.parse_args()
    require_ip_block()
    # Keep a caller's overrides from pointing the benchmark at an existing index.
    for name in ("HYBRIDSEARCH_INDEX_PATH", "HYBRIDSEARCH_MODEL_DIR"):
        os.environ.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="hs-bench-", dir="/private/tmp") as tmp:
        project = Path(tmp)
        home = project / "home"
        home.mkdir()
        os.environ["HOME"] = str(home)
        result = asyncio.run(benchmark(args, project))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
