# HybridSearch 0.1.1 release readiness

Release date 2026-12-11. Validation platform Apple M4 ARM64, macOS 15.6.1 and CPython 3.13.13.

## Local release artifact

- Wheel `dist/hybridsearch-0.1.1-py3-none-any.whl`
- Checksum manifest `dist/SHA256SUMS`
- Wheel SHA-256 `ed78b45070416c48a1e6affb9994238c70864650599bf65defb5601224dc5dca`

## Build and installation

`uv lock --check --offline` passed. The wheel was built with `uv build --offline --wheel` from the local cache. The release was installed from that wheel into two clean virtual environments using dependencies exported from the lockfile with hashes. `uv pip check` passed in both. The CLI reported version `0.1.1`, and the tested Python API imported from the installed wheel's `site-packages`.

## Offline testing and parity

| Check | Result |
|---|---|
| Full pytest suite against the installed wheel | 150 passed. Milvus Lite emitted its existing `pkg_resources` deprecation warning. |
| CLI smoke test with runtime dependencies only | Indexing, all three search modes, identical batch output from file and stdin, and source expansion passed. BM25 used a deliberately absent model path. |
| Single-query Python API | Matched 16 chunks and 96 rankings at k=5 and k=10. |
| Explicit Python search session | Matched the same 16 chunks and 96 rankings. |
| License and attribution | The wheel's license is byte-for-byte identical to the repository and upstream MIT license. Wheel metadata includes the license, the Zilliz copyright and the original MemSearch project link. |

Tests, comparisons and benchmarks ran with IP networking denied and Unix sockets available to Milvus Lite. The comparator used MemSearch `9cc2d70ad467692cc32102b240724ada4e969969` and verified the local model asset hashes. [Baseline and comparison rules](../evaluation/baseline/README.md)

## Release benchmarks

The installed wheel's repeated run measured **19.43 ms p50 and 28.24 ms p95** for warm search sessions. The first run measured 19.73 ms p50 and 30.27 ms p95, 0.27 ms above the p95 target. On the repeated run, 16 hybrid queries took 2.36 s in one batch at the median and 37.02 s in one pass of separate CLI processes. Both runs verified identical batch and single-query CLI hits, scores and order. The repeated cold CLI median was 2.31 s. [Comparative results and raw reports](../evaluation/README.md#hybridsearch-011-wheel-measurements)

## Release scope

The release contains explicit Python search sessions, the batch CLI and their documentation. Parallel model and database preparation and local RPC readiness probing are future work. [Changelog](../CHANGELOG.md) · [Cold-start study](../evaluation/README.md#cold-start-study)
