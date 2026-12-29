# Changelog

## 0.2.0

- Added optional Python AST and Tree-sitter chunking, symbol and call navigation, adaptive excerpts and experimental retrieval strategies.
- Added BGE-M3, Jina Code and E5 Small profiles with token-budgeted indexing.
- Added incremental caches, diagnostics and an opt-in Unix socket daemon with file monitoring and query batching.
- Added version, update checks, verified upgrades and rollback for Docker wrappers and dedicated wheel environments.
- Kept default indexing settings compatible with 0.1.4. Rebuild after changing chunking, model or indexed extensions.

## 0.1.4

- Added `status` and Python `HybridSearch.status()` for read-only freshness diagnostics with per-file changes.
- Added `--refresh` to `search` and `search-batch`, and `refresh=True` to Python searches and sessions. One scan and one lock cover the update and the entire query batch. Failed refreshes return no search results.
- Kept 0.1.3 indexes usable. Matching chunk IDs without source hashes yield `unknown` until an update confirms freshness. Incremental updates record source SHA-256 values beside the selected database without changing the collection or ranking.
- Updated the Docker wrapper and Agent Skill for changing projects and model-free BM25 queries on current indexes.

## 0.1.3

- Added offline Docker distribution for Linux AMD64 and ARM64, with a persistent index volume per project or Git worktree and a read-only model mount.
- Added native Linux parity and release checks, OCI image attestations, and offline image export instructions. The Python wheel and separately versioned model remain available.
- Retired the macOS standalone build. The macOS ARM64 wheel remains covered by the historical baseline.
- Preserved the search engine, index format, CLI and Python API.

## 0.1.2

- Added a macOS 15 ARM64 standalone archive with embedded CPython and an independently versioned BGE-M3 INT8 model archive.
- Added release automation for archive inventories, native library checks, offline smoke tests, upstream parity, third-party notices, SBOMs and SHA-256 checksums.
- Updated installation and architecture documentation and removed obsolete upstream repository configuration.
- Preserved the search engine, index format and existing CLI and Python API.

## 0.1.1 — 2026-12-11

- Added `async with engine.search_session()` for short, sequential series of Python searches. A session holds one index generation and reuses a Milvus Lite connection. It takes the exclusive project lock until exit. A competing operation on that index receives `IndexBusyError` or CLI exit code `5`. BM25 sessions work without a model.
- Added `hybridsearch search-batch --input FILE|-`. It validates the complete JSON array before opening the index and emits schema version `1` with one result per input query, in order. All three search modes use the same search session API.
- Hardened connection cleanup when client initialization is interrupted. Normal exit, exceptions and cancellation release the session connection and project lock.
- In the optimization benchmarks on the 16-query RU/EN corpus, warmed session searches measured 16.94 ms p50 and 25.02 ms p95. HybridSearch 0.1.0 measured 784.27 ms p50 and 797.68 ms p95 for repeated single calls. Three batch runs took 2.40 s at the median. One run using 16 separate CLI processes took 36.94 s with identical results. [Comparative benchmarks](evaluation/README.md#search-session-measurements)
- The release retains the existing retrieval algorithms, model, collection schema and chunking. The pinned MemSearch comparison covers dense, BM25 and hybrid at k=5 and k=10. [Baseline checks](evaluation/baseline/README.md)

[Release validation and wheel checksum](docs/release-0.1.1.md)

### Future work

Evaluate parallel preparation of the model and database and a bounded local RPC readiness check for Milvus Lite. These remain research items. [Cold-start study](evaluation/README.md#cold-start-study)

## 0.1.0

- Initial HybridSearch release with local ONNX embeddings, Milvus Lite, dense and BM25 retrieval, hybrid RRF, and incremental file indexing.
