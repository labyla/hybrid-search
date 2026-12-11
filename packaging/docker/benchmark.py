"""Measure the verified Docker runtime on the frozen technical corpus."""

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

import tomllib

PROJECT = "/worktrees/benchmark"


def docker(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["docker", *args], input=stdin, stdout=subprocess.PIPE, text=True, check=True).stdout


def timed(command, stdin=None):
    start = time.perf_counter()
    output = docker(*command, stdin=stdin)
    return 1000 * (time.perf_counter() - start), json.loads(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    corpus = repo / "evaluation/fixtures/technical"
    receipt = json.loads((args.archive_dir / "receipt.json").read_bytes())
    image = receipt["index_digest"]
    queries = [item["text"] for item in json.loads((corpus / "queries.json").read_bytes())]
    (inspect,) = json.loads(docker("image", "inspect", image))
    volume = "hybridsearch-benchmark-" + uuid.uuid4().hex
    docker("volume", "create", volume)
    try:
        base = [
            "run",
            "--rm",
            "-i",
            "--platform",
            "linux/" + receipt["architecture"],
            "--pull=never",
            "--init",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777",
            "--mount",
            f"type=bind,src={corpus},dst={PROJECT},readonly",
            "--mount",
            f"type=bind,src={args.model.resolve(strict=True)},dst=/model,readonly",
            "--mount",
            f"type=volume,src={volume},dst=/state",
        ]
        cli = [*base, image, "--project", PROJECT]
        index_ms, index = timed([*cli, "index", "--json"])
        assert index["data"]["indexed_chunks"] == 16
        cold = [timed([*cli, "search", queries[0], "--json"]) for _ in range(3)]
        batch = [timed([*cli, "search-batch", "--input", "-", "--json"], json.dumps(queries)) for _ in range(3)]
        assert all(result["data"]["results"][0]["hits"] == cold[0][1]["data"]["hits"] for _, result in batch)
        warm = json.loads(
            docker(
                *base,
                "--mount",
                f"type=bind,src={Path(__file__).resolve()},dst=/bench.py,readonly",
                "--entrypoint",
                "/usr/local/bin/python3.13",
                image,
                "/bench.py",
                "inside",
                stdin=json.dumps(queries),
            )
        )
    finally:
        docker("volume", "rm", volume)
    cold_ms = [duration for duration, _ in cold]
    batch_ms = [duration for duration, _ in batch]
    report = {
        **receipt,
        "hybridsearch_version": tomllib.loads((repo / "pyproject.toml").read_text())["project"]["version"],
        "host": platform.platform(),
        "docker_server": json.loads(docker("version", "--format", "{{json .Server}}")),
        "docker_reported_size_bytes": inspect["Size"],
        "corpus": str(corpus.relative_to(repo)),
        "model_revision": json.loads((repo / "packaging/model-manifest.json").read_bytes())["revision"],
        "index_ms": index_ms,
        "cold_cli_hybrid_ms": {"p50": statistics.median(cold_ms), "samples": cold_ms},
        "cold_cli_batch_16_ms": {"p50": statistics.median(batch_ms), "samples": batch_ms},
        **warm,
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")


def inside():
    import asyncio
    import resource

    from hybridsearch import HybridSearch

    async def run():
        queries = json.load(sys.stdin)
        with HybridSearch(PROJECT) as engine:
            async with engine.search_session() as session:
                assert await session.search(queries[0])
                samples = []
                for query in queries:
                    start = time.perf_counter()
                    await session.search(query)
                    samples.append(1000 * (time.perf_counter() - start))
        memory_peak = Path("/sys/fs/cgroup/memory.peak")
        return {
            "warm_python_session_hybrid_ms": {
                "p50": statistics.median(samples),
                "p95": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                "samples": samples,
            },
            "python_peak_rss_bytes": 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cgroup_peak_bytes": int(memory_peak.read_text()) if memory_peak.is_file() else None,
        }

    print(json.dumps(asyncio.run(run())))


if __name__ == "__main__":
    if sys.argv[1:] == ["inside"]:
        inside()
    else:
        main()
