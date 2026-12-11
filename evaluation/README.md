# Evaluating HybridSearch

The [pinned upstream baseline](baseline/README.md) covers dense, BM25 and hybrid rankings for 16 technical queries in Russian and English. Its corpus and artifact are frozen for regression checks. The model-selection fixture contains a separate set of 24 technical queries over 12 notes.

To compare the installed package against the baseline, run the following under the [offline macOS profile](baseline/README.md#independent-reproduction).

```sh
/usr/bin/sandbox-exec -p "$PROFILE" .venv/bin/python -B evaluation/compare.py \
  --upstream "$UPSTREAM" --model-dir "$MODEL_DIR" \
  --baseline evaluation/baseline/upstream-9cc2d70-macos-arm64.json
```

The comparator checks metadata and original primary-key behavior, then exercises all three public Python search modes at k=5 and k=10. Pass `--search-session` to use one explicit Python search session for the comparison. Scores may differ by up to `1e-6` and tied scores can appear in either order.

For model comparisons, point each run at a different prepared local bundle and keep the corpus and settings fixed.

```sh
/usr/bin/sandbox-exec -p "$PROFILE" .venv/bin/python -B evaluation/benchmark.py \
  --model-dir "$MODEL_DIR" --model-id gpahal/bge-m3-onnx-int8 \
  --model-revision 2b34e84df040034d4b9eabb62383a87c18955822 \
  --corpus evaluation/fixtures/model-selection --output /private/tmp/hybridsearch-model-report.json
```

The report groups Hit@K, Recall@K, MRR and nDCG by language, query type and retrieval mode. It includes a separate timing for fresh CLI startup, a fresh CLI query, ONNX session creation, query embedding, the Milvus Lite request and repeated requests through one Python API instance. Cold CLI means a new process with the normal operating system file cache. The request to Milvus Lite is timed separately from starting and closing the local database process.

## Initial model selection

The held-out corpus has 24 technical queries, with six literal and six semantic requests per language. BGE-M3 INT8 ranked a relevant fragment in the hybrid top five for every query. GTE multilingual INT8 matched the literal results and the English semantic results, and missed one Russian semantic query in the top five. BGE-M3 INT8 remains the initial model because Russian and English retrieval quality has priority.

| Model | Literal hybrid Hit@5 EN / RU | Semantic hybrid Hit@5 EN / RU | Semantic hybrid nDCG@10 EN / RU | Query embedding p50 | Bundle | Python peak RSS |
|---|---|---|---|---:|---:|---:|
| BGE-M3 INT8 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.833 | 20.84 ms | 559.8 MiB | 1338.7 MiB |
| GTE multilingual INT8 | 1.00 / 1.00 | 1.00 / 0.833 | 1.00 / 0.800 | 11.11 ms | 340.8 MiB | 1026.0 MiB |

[BGE-M3 measurements](baseline/model-selection-bge-m3.json) · [GTE measurements](baseline/model-selection-gte.json) · [GTE ONNX export](https://huggingface.co/onnx-community/gte-multilingual-base/tree/2edbf5e672aab465f9ed4c154a8b61791c082c69)

## HybridSearch 0.1.0 measurements against upstream

Both runs use BGE-M3 INT8 on the same macOS ARM64 host, versions of ONNX Runtime and Milvus Lite, and the same 16-query corpus. Opening and closing Lite per operation is included in the HybridSearch API timing. The upstream Python API keeps the client open, which accounts for most of the difference in repeat request time.

| Interval | Upstream p50 | HybridSearch 0.1.0 p50 |
|---|---:|---:|
| Cold CLI startup and help | 953.47 ms | 69.32 ms |
| Cold CLI hybrid search | 2973.88 ms | 2244.88 ms |
| ONNX session load | 648.50 ms | 615.23 ms |
| Query embedding | 15.79 ms | 19.49 ms |
| Hybrid request to Milvus Lite | 2.38 ms | 5.45 ms |
| Repeat hybrid search through one Python API instance | 17.96 ms | 784.27 ms |

[Upstream measurements](baseline/upstream-9cc2d70-macos-arm64.json) · [HybridSearch measurements](baseline/hybridsearch-bge-m3-macos-arm64.json)

## Search session measurements

The session run uses the frozen 16-query technical corpus and the same prepared BGE-M3 INT8 bundle. For reproduction, point `--corpus` at `evaluation/fixtures/technical` in the benchmark command above. `warm_python_search_session_hybrid_search` measures one request at a time after the first request opened the database and warmed the query path. [Search session report](performance/01-search-session.json)

With IP access denied, the session comparator matched 16 chunks and 96 rankings. The full test suite at this stage passed all 147 tests.

| Warm hybrid API | p50 | p95 |
|---|---:|---:|
| MemSearch `9cc2d70`, recorded baseline | 17.96 ms | 25.57 ms |
| HybridSearch 0.1.0, recorded baseline | 784.27 ms | 797.68 ms |
| HybridSearch one-shot API, session implementation | 779.01 ms | 791.21 ms |
| HybridSearch explicit session | 17.44 ms | 25.84 ms |

## Batch CLI measurements

Add `--batch-cli` to the benchmark command with the technical corpus to compare a batch with one new process per query. The benchmark checks the batch JSON against the individual results, including the returned order, hits and scores.

| Hybrid CLI on the 16-query corpus | Time | Samples |
|---|---:|---:|
| Separate processes | 36.94 s | 1 |
| One `search-batch` process | 2.40 s median | 3 |

The batch run also records 16.94 ms p50 and 25.02 ms p95 for the warmed Python session, and 2.36 s median for a single cold CLI query. [Batch report](performance/02-search-batch.json)

With IP access denied, the single-query API matched 16 chunks and 96 rankings at this stage. All 150 tests passed, including the batch contract checks for all three modes.

## HybridSearch 0.1.1 wheel measurements

Both release runs used the installed wheel and the same frozen technical corpus, local BGE-M3 INT8 assets, and backend settings. Each warm query series contains 16 samples. Each batch or cold CLI median uses three processes. The separate CLI total comes from one pass over all 16 queries. Batch results matched individual CLI results exactly in both runs.

| Interval | First release run | Repeat with runtime dependencies only |
|---|---:|---:|
| Warm Python search session, p50 / p95 | 19.73 / 30.27 ms | 19.43 / 28.24 ms |
| Warm single-query Python API, p50 / p95 | 767.87 / 786.60 ms | 762.01 / 782.40 ms |
| One cold hybrid CLI query, p50 | 2.91 s | 2.31 s |
| One batch of 16 queries, p50 | 3.05 s | 2.36 s |
| 16 separate hybrid CLI processes, total | 47.25 s | 37.02 s |

The first release run exceeded the 30 ms p95 target by 0.27 ms. The repeat met the target. [First release benchmark](performance/hybridsearch-0.1.1-macos-arm64.json) · [Repeat release benchmark](performance/hybridsearch-0.1.1-macos-arm64-repeat.json)

## Cold-start study

The readiness probe timed the existing Lite startup wrapper while an independent client connected to the Unix socket and called `has_collection`. The first successful RPC arrived at 64.9 ms p50. The startup wrapper returned at 523.1 ms p50. Lite 2.5.1 has no public setting for this wait, so a change would require taking ownership of more of the native subprocess lifecycle.

The parallel preparation probe alternated seven fresh processes per strategy for the same query. It used the current preparation and model verification code and compared the full hits. Both strategies retained the project lock and closed Milvus Lite before process exit. The isolated driver includes process launch and cleanup. The single cold CLI timing above comes from the production command.

| Cold hybrid experiment | p50 | p95 |
|---|---:|---:|
| Serial model and database preparation | 2.309 s | 2.507 s |
| Parallel model and database preparation | 1.692 s | 1.741 s |

The parallel probe saved about 0.62 s at the median. Database opening also took longer under parallel preparation, so the potential saving from the RPC readiness probe cannot be added to this result. Both experiments ran with IP access denied. Production continues to use the existing startup wrapper and serial preparation. [Cold-start study report](performance/03-cold-start-study.json)

## HybridSearch 0.1.3 Docker measurements

The Docker benchmarks use the checked OCI images, the frozen 16-query
technical corpus and the same BGE-M3 INT8 bundle. The local ARM64 run uses
the host CPU inside Docker Desktop's Linux VM. The AMD64 report describes
emulated execution on that machine. Native Linux CI produces its own
benchmark for each architecture.

```sh
python3 packaging/docker/benchmark.py dist/arm64 "$HS_MODEL_SOURCE" \
  --out /tmp/hybridsearch-docker-arm64.json
```

The benchmark takes the verified image and receipt produced by the Docker
acceptance pipeline. Cold single-query and batch timings use fresh containers
with normal host file caches. They include Docker startup and shutdown. The
warm timings reuse an open Python search session after one warm-up query.
[ARM64 data](performance/hybridsearch-0.1.3-docker-linux-arm64.json) · [Emulated AMD64 data](performance/hybridsearch-0.1.3-docker-linux-amd64-emulated.json) · [Release measurements](../docs/release-0.1.3.md#performance)
