# Runtime evaluation

[Completed Milvus Lite and Unix socket benchmark](milvus/README.md) · [Paired results](milvus/summary.json)

## Historical in-memory fallback

The sandbox denied Milvus Lite's local socket. Automatic approval timed out on the external runs, including retries after user approval. No production Milvus latency, daemon IPC, detached start/stop, idle RSS release or full suite result is claimed here.

The fallback used CPython 3.13.13 on macOS arm64, local quantized BGE-M3, the actual scanner, chunkers, search session, navigation, adaptive output and tokenizer. The in-memory adapter uses exact dense ranking, a simple word BM25 and RRF. Its scores cannot be compared directly with earlier Milvus scores. The control bypasses the navigation cache. The treatment reads the saved map and links. Order alternates by query. Both run in one process. The comparison tests equivalence of warm navigation. Preparation costs are measured separately.

## Search results

| Set | Any target first | Any in five | All in five | Mean content tokens | Median ms before / after | p95 ms before / after |
|---|---:|---:|---:|---:|---:|---:|
| Previous 460 | 288 | 402 | 375 | 1343.6 | 16.06 / 15.94 | 22.28 / 21.82 |
| New 100 | 54 | 100 | 90 | 1348.8 | 16.14 / 16.32 | 23.90 / 26.36 |

All 560 ordered source, start line and content signatures matched. Quality and token counts are identical. Each anchor requires a matching file, line range and stripped source line in the returned text. Tokens exclude JSON and prompt scaffolding. Timing differences in warm retrieval alone are inconclusive. The 100 frozen prompts use ten additional Python standard library files. Each category has 25 prompts generated from definitions, calls, pairs or docstrings. Some cases share targets. This is a separate synthetic corpus with lexical overlap, not an estimate of natural user traffic.

## Navigation costs

Generated rings of tiny Python files. Baseline is one full parse, warm time is the median of three reads. Every edge list matched. Time includes validating current file contents. Measurements cover navigation only.

| Files | Full graph ms | Warm graph ms | SQLite bytes |
|---|---:|---:|---:|
|100|11.52|8.33|106496|
|1000|108.57|84.35|786432|
|5000|603.48|369.51|3842048|

At 5000 files, symbols alone took 455.39 ms uncached, 463.28 ms to build and 376.16 ms warm with 1363968 bytes on disk. Building the graph cache took 638.18 ms. With module maps already cached, re-resolving versus loading links took 393.02 versus 366.79 ms across five trials including edge equality checks. CPU averaged 393.1 versus 367.4 ms. Process peak was 84.6 MB across both phases. Reading stats from a warm graph with stubbed manifest and row count took 0.113 ms median over 30 calls. This excludes CLI, socket, ps and database costs.

Body edits to 1 / 10 / 100 files reused 4999 / 4990 / 4900 module and link records. Incremental times were 376 / 370 / 374 ms versus 492 / 487 / 484 ms full. Interface changes can force full relinking. No constant-time update is claimed.

## Model and service

Thirty fresh Python processes took 2096 ms median including startup and shutdown. Inside each process, the first model load, validation and embedding took 1709 ms median versus 14.67 ms for the next embedding. Median process peak was 1436 MB. Some cold trials overlapped other work. These are isolated embedding operations, excluding database access and retrieval. The existing session already reused the model. The daemon extends reuse across client requests.

The in-process JSON handler was exercised with asynchronous clients using the real model and test store. It checks every response signature against the 100-query run. No response cache. CPU is summed over process threads. Peak RSS was 1493 MB for the whole run. The idle timer returned after 2.003 seconds for a two-second setting. Actual OS process exit remains unverified.

| Workload | Median ms | p95 ms | Queries/s | CPU ms/query |
|---|---:|---:|---:|---:|
|100 queries cycled 10 times|17.65|26.49|54.05|87.95|
|One query 1000 times|16.09|19.51|59.84|82.27|
|1 client, 200 requests|17.65|24.64|54.18|90.19|
|2 clients, 200 requests|36.22|49.97|53.31|90.69|
|4 clients, 200 requests|72.10|90.20|54.35|89.97|
|8 clients, 200 requests|158.83|201.69|49.73|97.79|

A single session executes requests serially. Extra clients increase queue time. The end of the load run overlapped a cache experiment. Use options.jsonl for the separate profiling and watch comparisons.

The live test used a temporary Git repository, real index deltas, BGE-M3, a mutable in-memory row adapter and a rebuilt test search view. Assertions checked all indexed contents and the top result after creation, edit, rename, delete, branch edit and checkout. Refresh including the test view took 32 / 156 / 895 ms for 1 / 10 / 100 added or edited files. This is separate from the graph-only experiment.

## Reproduction

Use an empty temporary directory T, the previous experiment root D containing bge, bge-m3/{p0,p1,p12,trees} and heldout, and the repository virtual environment with PYTHONPATH=src. Execute from the repository root. The frozen source hashes must match. RSS in the raw logs is Darwin ru_maxrss in bytes. Use disposable copies of the previous indexes.

```sh
python evaluation/runtime/freeze.py "$T/new" >"$T/queries.tsv" 2>"$T/sources.txt"
diff evaluation/runtime/queries.tsv "$T/queries.tsv"
diff evaluation/runtime/sources.txt "$T/sources.txt"
python evaluation/runtime/offline.py "$D" "$T" >"$T/offline.jsonl"
for n in 100 1000 5000; do python evaluation/runtime/scale.py "$T/scale" "$n"; done
python evaluation/runtime/inspect_cache.py "$T/scale/5000"
python evaluation/runtime/cold.py "$D/bge"
python evaluation/runtime/dispatch.py "$D" "$T"
python evaluation/runtime/dispatch.py "$D" "$T" --options-only
python evaluation/runtime/live.py "$D/bge" "$T"
```

For the Milvus run, build the additional index with the same model. Run quality.py on both source revisions, then load.py on the candidate. A pre-change source snapshot is needed because earlier work was uncommitted.

```sh
python -m hybridsearch --project "$T/new" --model-dir "$D/bge" index --json
PYTHONPATH="$T/base" python evaluation/runtime/quality.py "$D" "$T" >"$T/before"
python evaluation/runtime/quality.py "$D" "$T" >"$T/after"
python evaluation/runtime/load.py "$D" "$T"
```

## Separate option trials

Profiling off/on medians were 15.63/16.15 and 18.50/16.73 ms across two pairs of 100 queries each. CPU changed from 80.70 to 84.16 and 98.78 to 92.01 ms per query. No consistent direction emerged. Checking unchanged files off/on took 18.62/18.31 ms over 200 queries each with 93.12/88.43 CPU ms per query. The difference is within observed run variability. Peak RSS stayed at 1345 MB. No latency benefit is inferred from enabling file checks.
