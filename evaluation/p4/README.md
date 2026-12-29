# P4 retrieval strategies

## Protocol

The comparison uses local Milvus Lite, BGE-M3 INT8 and Python 3.13.13 on macOS arm64. The reference is P3 hybrid search with symbols, graph, adaptive output, caller context and semantic reranking, limited to five chunks. Each new switch runs alone over that reference and all four run together. Options default to off. Each query is embedded again for every arm. The six variants run in seeded random order per query within a shared locked generation. The function index is built during warmup, so the quality run measures steady state. Rank zero means a target was missed. Strict success needs the expected file, inclusive line and stripped anchor text for every target. MRR uses the final required rank. Content tokens use the unpadded BGE tokenizer without special tokens or metadata.

* Previous data includes the 560 development questions and the separate P3 set of 100. Previous English renderings are retained. The original 560 remain a separate result group for goal tracking.
* The new sample was frozen before implementing P4. It has 100 call and implementation pairs and 100 exception questions across 15 additional standard-library files. The generator names a caller and splits the target identifier, or extracts words from a raised exception. It uses direct syntactic calls and the nearest enclosing routine. Labels do not prove dynamic execution. Some questions share code or have other plausible answers. Vocabulary overlap with the source is high. This is a separate synthetic stress test, not a sample of agent task success.
* The paired quality logs record all 5,160 searches. The previous-data pass overlapped indexing and testing. Do not compare its raw latency with isolated prior benchmarks. The separate timing run uses the 200 new questions, a fresh process per arm, one model warmup and a navigation setup search before timing. Setup includes the navigation warmup query. Process CPU sums threads and peak RSS is Darwin ru_maxrss in bytes, excluding the Milvus subprocess. Each arm ran once. Small timing and memory differences are inconclusive.
* The suite ran all 24 test files with three pytest workers, including 10 new tests. All 261 passed. Milvus Lite reported a pkg_resources deprecation warning.

## Implementation

P4.1 inspects the verified direct call graph in both directions. It can recover a missing endpoint only if one is visible and the query supports the edge. P4.2 builds an in-memory sparse function index over verified source spans. It supplements the dense channel using term rarity, header, path and local line matches. It does not embed a second copy of every function. P4.3 routes queries using deterministic intent rules. It selects symbol and graph lookup, semantic reranking for behavior, or lexical retrieval for quoted literals. P4.4 reuses the query vector for a deeper dense request if term coverage is weak. Only a higher-coverage candidate can enter the tail. The graph and function stages resolve additional passages from the active database. No model download, schema migration or wider response budget is required.

## Reproduction

Use the previous D and T fixture directories from the [P3 protocol](../p3/README.md) with its additional corpus under T/p3/holdout. Use disposable copies, the project virtual environment, a new T/p4 folder and local Unix socket access. From the repository root run

```sh
export PYTHONPATH=src
python evaluation/p4/freeze.py "$T/p4" > "$T/queries.tsv" 2> "$T/sources.txt"
diff evaluation/p4/queries.tsv "$T/queries.tsv"
diff evaluation/p4/sources.txt "$T/sources.txt"
python -m hybridsearch --project "$T/p4" --model-dir "$D/bge" index --json
python evaluation/p4/run.py "$D" "$T" previous > "$T/p4-old.jsonl"
python evaluation/p4/run.py "$D" "$T" extra > "$T/p4-new.jsonl"
for v in base complete_pairs functions auto retry all; do
  python evaluation/p4/latency.py "$T/p4" "$D/bge" "$v"
done
```

The archived inputs old.jsonl and new.jsonl can be summarized without model access via `python evaluation/p4/report.py`. See [results](results.json), [timing](latency.jsonl), [frozen prompts](queries.tsv) and [input hashes](sources.txt).

## Results

Strict Top-5 requires all anchors. The 660 previous tasks include the original 560, so do not sum these columns.

| Arm | Original 560 | Previous 660 | New 200 | New pair / behavior | Wins / losses over 860 | Mean tokens over 860 |
|---|---:|---:|---:|---:|---:|---:|
| P3 | 483 | 583 | 186 | 91 / 95 | 0 / 0 | 1406.6 |
| Complete pairs | 485 | 585 | 190 | 95 / 95 | 6 / 0 | 1410.4 |
| Functions | 483 | 583 | 186 | 91 / 95 | 3 / 3 | 1406.3 |
| Auto | 483 | 583 | 186 | 91 / 95 | 0 / 0 | 1405.3 |
| Retry | 483 | 583 | 186 | 91 / 95 | 0 / 0 | 1406.6 |
| All four | 486 | 586 | 190 | 95 / 95 | 10 / 3 | 1409.3 |

P3 anchor ranks matched the archived baseline across the original 560. The combined run reached 776/860 (90.23%) across the mixed sample. It did not reach 90% on the original denominator. That requires 504/560, leaving 18 net improvements. On that set behavior fell from 146/185 to 145/185, pairs rose from 112/140 to 115/140, and local navigation gained one. Combined losses were P0 question 44 and P1.2 questions 5 and 6. All three are behavior questions. The 200 new prompts reached 95% strict Top-5, but completion MRR changed from 0.4961 to 0.4949. With pair completion alone it reached 0.5006.

The most conservative option is pair completion. The other three switches remain experimental. A small number of observed wins is insufficient to infer general improvements. The extra set uses formulaic English and explicit module names. Evaluate agent-authored tasks separately before claiming an end-to-end benefit.

## Isolated measurements on 200 fresh queries

|Arm|Setup ms|Median ms|p95 ms|CPU ms per request|Peak GB|
|---|---:|---:|---:|---:|---:|
|base|27.27|26.43|37.62|112.28|1.47|
|complete_pairs|28.09|29.76|42.11|124.06|1.55|
|functions|89.17|29.49|44.07|121.63|1.52|
|auto|26.25|28.72|42.17|120.57|1.45|
|retry|25.49|30.00|44.46|122.87|1.44|
|all|92.07|29.67|45.18|120.15|1.48|
