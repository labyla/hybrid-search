# HybridSearch 0.1.3 release validation

Docker is the primary distribution. The Python wheel and the independently
versioned BGE-M3 INT8 archive remain available. The search implementation,
schema, chunking, model identity, CLI and Python API were carried over from
0.1.2. The MIT license and Zilliz attribution were verified against the
repository.

## Repository layout

| Location | Role |
|---|---|
| `src/hybridsearch/` and `tests/` | Search engine, CLI, Python API and regression suite |
| `Dockerfile`, `.dockerignore` and `compose.yaml` | Runtime build, build context and offline Compose settings |
| `packaging/docker/` | Runtime assembly, project IDs, ELF and lifecycle checks, parity, benchmarks and OCI release validation |
| `packaging/` | Wheel and independently versioned model packaging |
| `.github/workflows/` | Native Linux CI, macOS wheel baseline, application release and model release |
| `evaluation/` | Frozen corpus, pinned MemSearch baseline and performance data |
| `docs/` | Architecture, distribution and user references, including historical release reports |

## Image contents

The wheel stage builds HybridSearch. The dependencies stage installs binary
wheels from `uv.lock` with SHA-256 verification and stages the runtime. The
final image contains pinned Debian Bookworm Slim, CPython 3.13.13, HybridSearch,
the locked CPU runtime dependencies, including ONNX Runtime and Milvus Lite,
shared libraries and their license notices. The build context and staging
filters exclude model assets, tests, benchmarks, caches and build inputs from
the installed application. The image runs as UID/GID 10001, with the project
and model mounted read-only and the index held in a separate named volume.
Both OCI platform exports carry SPDX SBOM and provenance attestations.
[Third-party notices](../THIRD_PARTY_NOTICES.md) · [Distribution guide](distribution.md)

## Validation and release

The Linux acceptance pipeline compares 16 chunks and 96 rankings per
architecture with the pinned MemSearch build at
`9cc2d70ad467692cc32102b240724ada4e969969`. The two programs share the same
container runtime, dependency versions, corpus, model, and settings. The
local macOS wheel pipeline compares with the historical macOS baseline.
GitHub Actions compares the macOS wheel with the pinned MemSearch build on
the same runner, using the same verifier and score tolerance.
[Evaluation reference](../evaluation/README.md)

| Environment | Installed tests | Retrieval parity | Native dependency check |
|---|---:|---|---|
| Native Linux ARM64 on GitHub Actions | 150 passed | 16 chunks and 96 rankings | 167 ELF files |
| Native Linux AMD64 on GitHub Actions | 150 passed | 16 chunks and 96 rankings | 169 ELF files |
| Linux ARM64 on Docker Desktop | 150 passed | 16 chunks and 96 rankings | 167 ELF files |
| Linux AMD64 emulated on the same host | 150 passed | 16 chunks and 96 rankings | 169 ELF files |
| macOS 15 ARM64 wheel in a clean virtual environment | 150 passed | 16 chunks and 96 historical rankings | Wheel contents and MIT notice |

Both native Linux jobs passed before the macOS standalone pipeline was retired.
The first hosted macOS job passed all installed tests and exposed a difference
in dense scores when compared directly with the historical machine. The
frozen historical record remains available for local verification.
[Initial GitHub Actions run](https://github.com/labyla/hybrid-search/actions/runs/48738659169)

Both Docker images passed offline CLI and batch comparisons in all three modes,
BM25 without a model mount, source expansion, incremental indexing and
rebuild. A second operation against the held volume returned code 5.
Stopping the session returned 130, reaped the Milvus Lite process and removed
its socket. A fresh container then reopened the persisted index. The ARM64
Compose run verified distinct volumes and container paths for two worktree
roots. Saving and loading the platform image preserved its runtime layers and
configuration. The existing independent model archive passed its manifest,
license and checksum checks.

The local multi-platform OCI dry run preserved the assembled digest through
an ORAS copy between local layouts and verified its SHA-256 manifest. The
release assembly rejected the emulated AMD64 receipt with its default
settings. Ruff, workflow lint and all five Mermaid diagrams passed validation.

## Performance

Measurements use the same local BGE-M3 INT8 bundle and frozen 16-query
technical corpus on macOS 15.6.1 and Docker Engine 29.10.1. Each cold median
uses three fresh containers and normal host file caches. The warm series
contains 16 queries after warm-up. Container peak memory comes from the
Linux cgroup and includes the child process and filesystem cache.

| Metric | Linux ARM64 | Linux AMD64 emulated |
|---|---:|---:|
| Compressed OCI runtime layers | 137.1 MiB | 149.7 MiB |
| Uncompressed OCI runtime layers | 438.2 MiB | 457.3 MiB |
| OCI export with SPDX and provenance | 139.6 MiB | 152.2 MiB |
| Indexing 16 chunks | 6.39 s | 13.90 s |
| Cold hybrid CLI, p50 | 3.55 s | 6.03 s |
| Cold batch of 16 queries, p50 | 3.83 s | 7.63 s |
| Warm hybrid session, p50 / p95 | 26.2 / 48.8 ms | 142.4 / 252.5 ms |
| Python peak RSS | 1143.7 MiB | 1188.4 MiB |
| Container peak memory during warm run | 1.75 GiB | 1.83 GiB |

[ARM64 benchmark data](../evaluation/performance/hybridsearch-0.1.3-docker-linux-arm64.json) · [Emulated AMD64 benchmark data](../evaluation/performance/hybridsearch-0.1.3-docker-linux-amd64-emulated.json)

## Local candidate and release gate

The combined local OCI archive is 305,969,664 bytes and the installed and
tested wheel is 32,679 bytes. Both are in the local `dist/0.1.3/` directory.
The combined image loads as `verified:latest` and both platform variants
start with the network disabled.

```sh
(cd dist/0.1.3 && shasum -a 256 -c SHA256SUMS)
docker load -i dist/0.1.3/hybridsearch-0.1.3-docker-local.oci.tar
export HS_IMAGE=verified:latest
```

The local host is an Apple Silicon Mac running Linux containers through
Docker Desktop. The Linux ARM64 run executes natively inside the Docker VM.
The local Linux AMD64 run uses emulation. Native AMD64 acceptance runs on
GitHub Actions. The standalone build is retired and its validation report
and license notices remain in the repository.
[Historical macOS standalone report](release-0.1.2.md)

Use the version check, independent native pipelines and release dry run
described in the distribution guide. On an authorized tag run, publication
uses the digests from the checksummed OCI exports.
[Run and release instructions](distribution.md#release-validation-and-publication)
