# Milvus Lite and Unix socket benchmark

The measurements in this folder supersede the in-memory fallback for production search. They use the source checkout, CPython 3.13.13, macOS arm64, Milvus Lite 2.5.1, PyMilvus 2.6.8 and local BGE-M3 INT8. The comparison uses the pre-runtime source snapshot and the current source, with identical indexes, Python AST or Tree-sitter, symbols, graph, pair ranking, adaptive output and at most five results. No result cache was used.

## Method

The previous 460 queries cover five frozen corpora. The extra 100 use ten separate Python standard library files. These are synthetic prompts derived from names, calls and docstrings. They can share targets and have higher lexical overlap than real agent traffic. The new index contained 355 chunks across all ten files. The initial build overlapped a preliminary lifecycle test. Its wall time is excluded.

* Strict Top-1 and Top-5 require all targets in the first one or five returned fragments. Any1 and Any5 accept one matching target. MRR is the reciprocal of the last required rank or zero on a miss. An anchor must match absolute source, line span and stripped text.
* Tokens use the unpadded BGE tokenizer without special tokens on result bodies only. Bytes count UTF-8 content. This excludes prompts, transport, metadata and additional agent reads.
* Two direct warm session passes per revision in ABBA order include re-embedding and search. Times exclude process startup, database opening, navigation setup, grading and token counts. The summary uses the median of two samples per query then the median and nearest-rank p95 across queries. Peak RSS is the process high-water mark over six sequential projects, including the scoring tokenizer. The second pass additionally records bytes and hit counts.
* Socket replay checks ordered source, start line and body signatures for every query against direct search. Request time includes JSON, Unix socket transport and queue time. Each corpus gets its own process. Live statistics include the warmup. The daemon's own profile excludes client queue time.
* Load tests use only the additional 100 queries. A thread opens a new connection per request. Warm cycles the set ten times. Repeat runs one query 1,000 times. Each concurrency level processes 200 total queries. Each options combination gets one block of 100 queries. Performance deltas between short blocks are descriptive only. CLI samples include launching a new Python interpreter. Cold CLI includes model and database startup with an existing on-disk index and navigation cache. The warm CLI subset uses the first ten prompts.
* RSS snapshots and cumulative CPU seconds cover the Python server process, excluding the Milvus subprocess, clients and OS page cache. CPU ms per query sum thread time. Cold RSS is the largest child high-water mark observed. Memory numbers use decimal MB. Idle RSS is sampled two seconds after the last diagnostic operation.
* The first live check saw an index busy error immediately after socket disappearance. The repeat explicitly measured socket removal, lock release and process termination separately. The stop response acknowledges a shutdown request. Polling granularity is about 20 ms, or 100 ms for idle detection. A process with zombie status has already released its address space.
* The live repository test uses real Git checkout, verifies search results after each change and reopens Milvus to compare every final row to disk. The 1/10/100 changes there include additions. Separate scale tests edit existing files. Their 100 distinct one-line templates repeat at larger sizes to measure scan and storage costs with embedding reuse. They are unsuitable for extrapolating initial indexing time to unique source files.

## Reproduction

Follow the parent README for the previous benchmark root D, temporary directory T, pre-change snapshot and frozen CPython files. Use the source virtual environment with PYTHONPATH=src. Run the initial index command and the first two quality passes in the parent README, then run these commands from the repository root with local socket access. Use disposable corpora and an empty T for fresh trials.

```sh
python evaluation/runtime/load.py "$D" "$T" > "$T/load.jsonl"
python evaluation/runtime/socket_live.py "$D/bge" "$T" > "$T/real_live.jsonl"
python evaluation/runtime/socket_quality.py "$D" "$T" > "$T/socket_quality.jsonl"
python evaluation/runtime/quality.py "$D" "$T" > "$T/after2"
PYTHONPATH="$T/base" python evaluation/runtime/quality.py "$D" "$T" > "$T/before2"
python evaluation/runtime/milvus_scale.py "$T" "$D/bge" > "$T/milvus_scale.jsonl"
```

To recalculate summary.json, place the four direct logs under this folder with the .jsonl extension and copy the socket_quality.jsonl and load.jsonl logs alongside them. Run `python evaluation/runtime/summarize_milvus.py`. The script checks repeatability and signature agreement. Absolute paths are part of signatures, so compare runs within one location.

## Results on real Milvus indexes

All 560 daemon responses matched the direct candidate signatures. The six separate index snapshots contained 112 files, 2,042 chunks, 3,988 symbols and 2,286 edges, occupying 26.89 MB in aggregate. The warm socket replay took 17.21 ms median and 24.22 ms p95. Each process loaded its own model once. The first request across six fresh daemons took 1.79–2.06 seconds.

| Workload | N | Median ms | p95 ms | Queries/s | CPU ms per query |
|---|---:|---:|---:|---:|---:|
| Cold CLI | 30 | 2300.07 | 2567.56 | — | — |
| CLI with running daemon | 10 | 72.49 | 127.65 | — | — |
| Warm socket | 1000 | 17.69 | 25.27 | 54.19 | 84.16 |
| One repeated query | 1000 | 15.25 | 18.55 | 62.86 | 76.72 |
| 1 client | 200 | 17.58 | 24.59 | 54.83 | 84.71 |
| 2 clients | 200 | 37.07 | 46.11 | 53.50 | 88.19 |
| 4 clients | 200 | 74.94 | 90.60 | 52.96 | 89.31 |
| 8 clients | 200 | 150.56 | 190.65 | 51.20 | 91.54 |
| Profile on | 100 | 15.57 | 20.90 | 61.47 | 73.83 |
| Profile off | 100 | 16.34 | 21.83 | 58.99 | 76.55 |
| Profile and watch on | 100 | 16.84 | 22.89 | 57.19 | 76.13 |

A single queue limits throughput. With eight clients the server reported p95 of 24.37 ms over its rolling 1,000 requests, while the eight-client block measured 190.65 ms end to end. These use different windows and the service profile excludes queue time. The profiling comparison is too short to establish a benefit. The process started in about 110 ms with 28.8 MB RSS before model loading. It reached 1,309 MB sampled after the first 101 requests, 1,203 MB after the warm block and 679 MB at idle. Other configurations sampled up to 1,387 MB. The largest cold CLI high-water mark was 1,575 MB. The long-lived server reported one model load over 2,911 successful searches (99.966% reuse). No result cache was used.

The stats and doctor CLI calls took 76 and 75 ms respectively. Manual stops in the load experiment released the lock by the first check at about 25–26 ms, with exit after 220–282 ms. In one replay the socket was already absent at 0.34 ms while the lock was only observed released at 25.69 ms. A two-second idle timeout took 3.00 seconds to become unreachable, then about 227 ms to exit. The idle check runs at up to one-second intervals. Wait for actual index availability before opening another session.

| Git fixture event | Refresh ms | First complete query ms |
|---|---:|---:|
| Create | 569 | 600 |
| Edit | 569 | 706 |
| Rename | 534 | 681 |
| Delete | 535 | 697 |
| Branch edit | 563 | 708 |
| Checkout | 538 | 659 |
| 1 added file | 568 | 747 |
| 10 added or edited files | 628 | 769 |
| 100 added or edited files | 1428 | 1469 |

All assertions passed after waiting for shutdown, including a direct comparison of all 101 final database records to the working tree. These refresh timings include closing and reopening the session in the end-to-end column. The internal timer starts after closing the previous session.

## Paired search quality and context

All four passes agreed on target ranks, ordered signatures and content tokens. Strict quality and context therefore apply to both revisions and the socket replay.

| Queries | All in first | Any in first | All in five | Any in five | Completion MRR | Mean hits | Mean tokens | Mean bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous 460 | 168 | 291 | 380 | 400 | .5624 | 3.863 | 1347.08 | 4673.94 |
| Extra 100 | 40 | 54 | 91 | 100 | .6308 | 4.060 | 1354.97 | 4751.77 |
| All 560 | 208 | 345 | 471 | 500 | .5746 | 3.898 | 1348.49 | 4687.84 |

Behavior descriptions accounted for 47 misses (138/185 complete), pairs for 33 (107/140), usage for six (54/60), cross-file for two (38/40) and local pairs for one (9/10). Definitions (90/90), calls (25/25) and tests (10/10) were complete. Category counts reflect the frozen labels and vary in difficulty. The 100 generated prompts are particularly likely to match literal source tokens.

| Direct warm queries | Baseline median / p95 ms | Candidate median / p95 ms |
|---|---:|---:|
| Previous 460 | 16.64 / 23.67 | 18.45 / 28.84 |
| Extra 100 | 19.61 / 27.75 | 18.50 / 26.29 |
| All 560 | 17.09 / 24.70 | 18.46 / 28.01 |

Median direct warm latency increased 8.0% overall. The direction differs by corpus. With just two passes and setup excluded, these data do not establish which feature accounts for the variation. Peak direct evaluation RSS reached 2.11 GB in the baseline and 2.39 GB in the candidate. These peaks include scoring and repeated model initialization across corpora. The clearest gain came from reusing a daemon across CLI invocations. The two CLI samples differ in size.

## Scale and refresh

The daemon built each fresh index on the first watched search. Subsequent phases edited exactly 1, 10 and 100 existing files on the same index, with new return values. Each phase was followed by ten unchanged queries. The final direct status was fresh. The three folders used 100 distinct bodies each before edits, so vector reuse is high. Milvus logged a fallback to client timestamps during iterator checks on the two larger projects. No freshness assertion failed.

| Files | Initial refresh s | 1 edit s | 10 edits s | 100 edits s | Disk after edits MB | Server RSS after edits MB |
|---|---:|---:|---:|---:|---:|---:|
|100|4.221|0.609|0.662|1.412|1.68|1325|
|1000|4.806|0.925|1.019|1.646|6.67|1365|
|5000|9.378|2.407|2.560|3.409|28.58|1355|

| Files | First response including build s | Response after 1 edit s | After 10 edits s | After 100 edits s |
|---|---:|---:|---:|---:|
|100|4.263|0.639|0.698|1.451|
|1000|4.987|1.095|1.186|1.809|
|5000|10.221|3.118|3.261|4.154|

These are single observations per size and edit count. Index refresh time includes model initialization on a new index. End-to-end response also includes checking the directory, closing a previous session if present, loading navigation data and searching. The earlier graph-only benchmark is separate. Its times should not be added to these measurements.

## Operational notes

The first ten direct CLI queries had a median of 2331.92 ms compared with 72.49 ms for those same ten prompts through the CLI daemon flag (32.2 times faster). The daemon was already warm. The standalone cold sample of 30 is retained for comparison. Start and stop are asynchronous with respect to loading the embedding model and releasing index resources respectively.

## Matched watch checks

After the 245 tests passed across 22 files, each completed scale index was opened twice with a fresh daemon, first with file checks disabled and then enabled. Each phase used a warmup and 20 timed requests for the same symbol. No files changed. The refresh counter stayed at zero without checks and at one with checks. CPU estimates include a stats request. To reproduce, pass the model directory and the three scale folders in ascending order to watch_compare.py.

| Files | Median off / on ms | p95 off / on ms | CPU off / on ms per request | RSS off / on MB |
|---|---:|---:|---:|---:|
|100|9.81 / 16.97|10.98 / 18.69|48.6 / 56.9|1348 / 1329|
|1000|10.10 / 78.17|10.79 / 80.09|48.7 / 120.6|1312 / 1311|
|5000|11.90 / 348.96|12.54 / 364.26|48.0 / 406.6|1341 / 1339|

On 5,000 files, scanning before every query increased median latency by about 29 times. For repeated reads on large worktrees, leave watch off and use an explicit refreshed search after edits or checkout. Use watch when automatic freshness is worth this cost. The next optimization to evaluate is filesystem event tracking with a fallback scan if events are lost.

The test suite ran one pytest process per file with at most four workers and the local BGE-M3 model. Milvus Lite emitted a pkg_resources deprecation warning. The benchmark scripts and documentation changed. Search engine code and installed binaries remained unchanged during this evaluation.
