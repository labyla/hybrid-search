"""Record or verify the pinned upstream search baseline on macOS ARM64."""

from __future__ import annotations

import argparse
import asyncio
import errno
import hashlib
import json
import math
import os
import platform
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

UPSTREAM_SHA = "9cc2d70ad467692cc32102b240724ada4e969969"
MODEL = "gpahal/bge-m3-onnx-int8"
MODEL_REVISION = "2b34e84df040034d4b9eabb62383a87c18955822"
MODEL_FILES = {
    "model_quantized.onnx": "16de7ea1146ca427e14938ec3e9abfdcaff0e6ac76434cd693ac35d761250bcb",
    "tokenizer.json": "249df0778f236f6ece390de0de746838ef25b9d6954b68c2ee71249e0a9d8fd4",
}
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "technical"
TOP_K = (5, 10)
DEPENDENCIES = ("milvus-lite", "pymilvus", "onnxruntime", "tokenizers", "numpy", "huggingface-hub", "click")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_ip_block() -> None:
    with socket.socket() as test_socket:
        test_socket.settimeout(1)
        if test_socket.connect_ex(("127.0.0.1", 9)) not in (errno.EPERM, errno.EACCES):
            raise SystemExit("Run under the IP-denial profile documented in evaluation/baseline/README.md.")


def check_upstream(path: Path) -> None:
    sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if sha != UPSTREAM_SHA:
        raise SystemExit(f"Expected upstream {UPSTREAM_SHA}, found {sha}")
    subprocess.run(
        ["git", "-C", str(path), "diff", "--exit-code", sha, "--", "src/memsearch", "pyproject.toml", "uv.lock"],
        check=True,
    )


def measurement(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "samples": len(samples),
        "p50_ms": round(statistics.median(ordered) * 1000, 3),
        "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000, 3),
    }


def as_fixture_record(row: dict, compute_id) -> dict:
    content_hash = hashlib.sha256(row["content"].encode()).hexdigest()[:16]
    source = Path(row["source"])
    start, end = row["start_line"], row["end_line"]
    expected_id = compute_id(str(source), start, end, content_hash, MODEL)
    if row["chunk_hash"] != expected_id:
        raise ValueError(f"Unexpected primary key for {source}:{start}:{end}")
    relative = source.relative_to(FIXTURES).as_posix()
    stable_id = compute_id(relative, start, end, content_hash, MODEL)
    return {
        "id": stable_id,
        "source": relative,
        "start_line": start,
        "end_line": end,
        "heading": row["heading"],
        "heading_level": row["heading_level"],
        "content": row["content"],
    }


def result_hits(rows: list[dict], ids: dict[str, str]) -> list[list]:
    return [[ids[row["chunk_hash"]], row["score"]] for row in rows]


def standalone_search(store, mode: str, data, top_k: int) -> list[dict]:
    field, metric = {"dense": ("embedding", "COSINE"), "bm25": ("sparse_vector", "BM25")}[mode]
    hits = store._client.search(
        collection_name=store._collection,
        data=[data],
        anns_field=field,
        search_params={"metric_type": metric},
        limit=top_k,
        output_fields=store._QUERY_FIELDS,
    )[0]
    return [{**hit["entity"], "score": hit["distance"]} for hit in hits]


def measure_cli(tmp: Path, database: str, query: str, upstream: Path, cache: Path) -> dict:
    home = tmp / "home"
    home.mkdir()
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(upstream / "src"),
        "HF_HUB_CACHE": str(cache),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cli = [sys.executable, "-m", "memsearch"]
    commands = {
        "cold_cli_help": (5, ["--help"]),
        "cold_cli_hybrid_search": (
            3,
            ["search", query, "--provider", "onnx", "--model", MODEL, "--milvus-uri", database, "-k", "10", "-j"],
        ),
    }
    report = {}
    for label, (repeats, args) in commands.items():
        times = []
        for _ in range(repeats):
            start = perf_counter()
            result = subprocess.run(
                [*cli, *args],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            times.append(perf_counter() - start)
            if result.returncode:
                raise RuntimeError(result.stderr)
            if label == "cold_cli_hybrid_search" and not json.loads(result.stdout):
                raise RuntimeError("CLI benchmark returned no search results")
        report[label] = measurement(times)
    return report


def quality(records: list[dict], queries: list[dict], rankings: dict) -> dict:
    from metrics import metrics

    scores = defaultdict(list)
    for query in queries:
        gold = [
            row["id"]
            for row in records
            if any(
                row["source"] == source and row["start_line"] <= end and row["end_line"] >= start
                for source, start, end in query["relevant"]
            )
        ]
        if not gold:
            raise ValueError(f"No indexed lines match the relevance labels for {query['id']}")
        for mode, ranking in rankings["10"][query["id"]].items():
            groups = (f"{query['language']}/{query['kind']}/{mode}", f"{query['language']}/all/{mode}")
            for group in groups:
                scores[group].append(metrics([row[0] for row in ranking], gold))
    return {
        group: {
            "queries": len(rows),
            **{metric: round(statistics.mean(row[metric] for row in rows), 6) for metric in rows[0]},
        }
        for group, rows in sorted(scores.items())
    }


async def capture(upstream: Path, cache: Path, tmp: Path, *, measure_cli_performance: bool = True) -> dict:
    import onnxruntime
    from memsearch import MemSearch
    from memsearch.chunker import compute_chunk_id

    queries = json.loads((FIXTURES / "queries.json").read_text())
    database = str(tmp / "reference.db")
    timings: dict[str, list[float]] = defaultdict(list)
    original_session = onnxruntime.InferenceSession

    def timed_session(*args, **kwargs):
        start = perf_counter()
        session = original_session(*args, **kwargs)
        timings["onnx_session_load"].append(perf_counter() - start)
        return session

    with patch.object(onnxruntime, "InferenceSession", timed_session):
        start = perf_counter()
        engine = MemSearch(
            paths=[FIXTURES],
            embedding_provider="onnx",
            embedding_model=MODEL,
            milvus_uri=database,
        )
        timings["initial_python_api_construction"].append(perf_counter() - start)

    with engine:
        start = perf_counter()
        report = await engine.index_with_report()
        timings["initial_index"].append(perf_counter() - start)
        if report.failed_files or report.indexed_chunks == 0:
            raise ValueError(f"Baseline indexing failed: {report}")
        start = perf_counter()
        repeat = await engine.index_with_report()
        timings["unchanged_index"].append(perf_counter() - start)
        if repeat.failed_files or repeat.indexed_chunks:
            raise ValueError(f"Unchanged baseline unexpectedly indexed fragments: {repeat}")
        chunks = engine.store.query()
        records = [as_fixture_record(row, compute_chunk_id) for row in chunks]
        ids = {row["chunk_hash"]: record["id"] for row, record in zip(chunks, records, strict=True)}
        rankings = {str(k): {} for k in TOP_K}
        query_embeddings = {}
        for query in queries:
            query_embeddings[query["id"]] = (await engine._embedder.embed([query["text"]]))[0]
        for k in TOP_K:
            for query in queries:
                qid, query_text = query["id"], query["text"]
                dense = standalone_search(engine.store, "dense", query_embeddings[qid], k)
                bm25 = standalone_search(engine.store, "bm25", query_text, k)
                hybrid = await engine.search(query_text, top_k=k)
                rankings[str(k)][qid] = {
                    mode: result_hits(rows, ids)
                    for mode, rows in (("dense", dense), ("bm25", bm25), ("hybrid", hybrid))
                }

        embed = engine._embedder.embed
        store_search = engine.store.search

        async def timed_embed(*args, **kwargs):
            start = perf_counter()
            result = await embed(*args, **kwargs)
            timings["query_embedding"].append(perf_counter() - start)
            return result

        def timed_search(*args, **kwargs):
            start = perf_counter()
            result = store_search(*args, **kwargs)
            timings["milvus_lite_hybrid_search"].append(perf_counter() - start)
            return result

        with patch.object(engine._embedder, "embed", timed_embed), patch.object(engine.store, "search", timed_search):
            for query in queries:
                start = perf_counter()
                await engine.search(query["text"], top_k=10)
                timings["warm_python_api_hybrid_search"].append(perf_counter() - start)

    rss = {
        "python_process_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "milvus_lite_child_peak_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }
    performance = {key: measurement(values) for key, values in timings.items()}
    if measure_cli_performance:
        performance.update(measure_cli(tmp, database, queries[0]["text"], upstream, cache))
    performance.update(rss=rss, database_bytes=Path(database).stat().st_size)
    return {
        "schema_version": 1,
        "upstream_sha": UPSTREAM_SHA,
        "upstream_lock_sha256": sha256(upstream / "uv.lock"),
        "environment": {
            "architecture": platform.machine(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "dependencies": {package: version(package) for package in DEPENDENCIES},
            "external_ip_blocked": True,
        },
        "model": {
            "id": MODEL,
            "revision": MODEL_REVISION,
            "dimension": engine._embedder.dimension,
            "files": {
                name: {"sha256": digest, "bytes": (cache / snapshot_path() / name).stat().st_size}
                for name, digest in MODEL_FILES.items()
            },
        },
        "settings": {
            "max_chunk_size": 1500,
            "overlap_lines": 2,
            "embedding_batch_size": 32,
            "dense_index": "FLAT",
            "dense_metric": "COSINE",
            "bm25_analyzer": "Milvus default (standard)",
            "sparse_index": "SPARSE_INVERTED_INDEX",
            "rrf_k": 60,
            "top_k": list(TOP_K),
        },
        "corpus": {
            path.relative_to(FIXTURES).as_posix(): sha256(path)
            for path in sorted(FIXTURES.rglob("*"))
            if path.is_file()
        },
        "chunks": sorted(records, key=lambda row: (row["source"], row["start_line"], row["id"])),
        "rankings": rankings,
        "metrics": quality(records, queries, rankings),
        "performance": performance,
    }


def snapshot_path() -> Path:
    return Path("models--gpahal--bge-m3-onnx-int8", "snapshots", MODEL_REVISION)


def seed_cache(cache: Path, model_dir: Path) -> None:
    snapshot = cache / snapshot_path()
    snapshot.mkdir(parents=True, exist_ok=True)
    ref = snapshot.parent.parent / "refs" / "main"
    ref.parent.mkdir()
    ref.write_text(MODEL_REVISION, encoding="utf-8")
    for name, digest in MODEL_FILES.items():
        source = model_dir / name
        if not source.is_file() or sha256(source) != digest:
            raise SystemExit(f"Missing or different model artifact: {source}")
        (snapshot / name).symlink_to(source)


def verify(reference: dict, captured: dict) -> None:
    for key in ("schema_version", "upstream_sha", "upstream_lock_sha256", "settings", "corpus", "model", "chunks"):
        if reference[key] != captured[key]:
            raise ValueError(f"Baseline differs in {key}")
    for top_k, queries in reference["rankings"].items():
        for query, modes in queries.items():
            for mode, expected in modes.items():
                actual = captured["rankings"][top_k][query][mode]
                # Normalize ordering only for groups tied within the float tolerance.
                tolerance = 1e-6
                if len(actual) == len(expected):
                    start = 0
                    while start < len(expected):
                        end = start + 1
                        while end < len(expected) and abs(expected[end][1] - expected[start][1]) <= tolerance:
                            end += 1
                        reference_group = sorted(expected[start:end])
                        actual_group = sorted(actual[start:end])
                        if all(
                            left[0] == right[0] and abs(left[1] - right[1]) <= tolerance
                            for left, right in zip(reference_group, actual_group, strict=True)
                        ):
                            start = end
                        else:
                            break
                    if start == len(expected):
                        continue
                raise ValueError(f"Ranking differs for k={top_k}, query={query}, mode={mode}: {expected} != {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Checkout at the pinned upstream SHA")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory holding the two verified model files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", type=Path, help="Compare deterministic results against this baseline")
    args = parser.parse_args()
    require_ip_block()
    upstream = args.upstream.resolve(strict=True)
    check_upstream(upstream)
    sys.path.insert(0, str(upstream / "src"))
    with tempfile.TemporaryDirectory(prefix="hs-base-", dir="/private/tmp") as tmp_dir:
        tmp = Path(tmp_dir)
        cache = tmp / "hub"
        seed_cache(cache, args.model_dir.resolve())
        os.environ.update(HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        result = asyncio.run(capture(upstream, cache, tmp))
    if args.verify:
        verify(json.loads(args.verify.read_text()), result)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(  # noqa: T201
        f"{'Verified' if args.verify else 'Recorded'} {len(result['chunks'])} chunks and "
        f"{sum(len(queries) for queries in result['rankings'].values()) * 3} rankings"
    )


if __name__ == "__main__":
    main()
