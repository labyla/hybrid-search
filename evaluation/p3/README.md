# P3 evaluation

The production store was Milvus Lite 2.5.1 on macOS arm64 with local BGE-M3 INT8 and Python 3.13.13. All daemon runs used real Unix sockets. No full response cache was used. Existing [P2 measurements](../runtime/milvus/README.md) supply the reference for watch, scale and filesystem events. The comparisons use the same generator and machine in different runs. OS caching and other work can affect timing. No statistical significance claim is made.

## P3.1 and P3.2

The existing three scale indexes were opened with and without watch, one warmup then 20 repeated lookups per setting. The reference checked all files on every search. This implementation uses native macOS kqueue vnode notifications, plus periodic reconciliation and scan fallback. Unlike a recursive FSEvents stream this costs one descriptor per monitored path. Linux and other unsupported platforms use the scan fallback. No new dependency is required.

| Files | Previous watch median ms | P3 off / on ms | P3 watch p95 ms | Previous / P3 CPU ms per watched query |
|---|---:|---:|---:|---:|
|100|16.97|10.03 / 12.75|17.23|56.9 / 61.6|
|1000|78.17|15.74 / 14.40|18.90|120.6 / 66.7|
|5000|348.96|13.89 / 14.83|16.35|406.6 / 59.6|

At 5000 files the final watch sample used 1494 MB server RSS and the corresponding scale fixture used 5001 watch descriptors. The previous watch sample used 1339 MB. RSS snapshots include the Python server and exclude the Milvus child process. The audit interval is 60 seconds. A change to an unrelated directory entry may trigger a reconciliation.

The scale build uses 100 distinct one-line templates repeated at larger sizes. Each edit phase changes return values of existing files. The first request includes refresh, navigation and search. Times below include the event system and open-store refresh together. They cannot isolate the two effects on edits.

| Files | First build and search before / after ms | 1 edit before / after ms | 10 edits before / after ms | 100 edits before / after ms |
|---|---:|---:|---:|---:|
|100|4263 / 4301|639 / 43|698 / 118|1451 / 783|
|1000|4987 / 5172|1095 / 193|1186 / 302|1809 / 1070|
|5000|10221 / 12032|3118 / 877|3261 / 1084|4154 / 2430|

The tradeoff is slower initial setup. For an edit in a 5000-file project, the refresh timer was 479 ms for one file and 1894 ms for 100. This timer now includes scanning and subscription setup, so the end-to-end columns are the more comparable measurement. The final index was 28.67 MB. The iterator reported a fallback to client timestamps on the larger projects. All direct freshness checks passed.

On the temporary Git fixture, the first responses after create, edit, rename, delete, branch edit and checkout took 33, 26, 15, 13, 25 and 16 ms. Nine refreshes reused an open store. The final 101 rows were verified against disk after shutdown. The daemon still checks project scope and model compatibility. Full reconciliations handle path set changes and explicit refreshes. The store is closed on failed refresh before retry.

## P3.3 and P3.4

The 560 previous queries are development data. All variants use a warm session with symbols, graph, adaptive output and at most five hits. The base variant disables both new ranking options. Strict success requires every expected source, line and anchor text. MRR uses the final required rank. Token counts exclude metadata. The first broader rerank replaced the entire candidate list, winning 15 queries and losing 16. The retained version protects the leading three of five hybrid candidates before navigation and uses the same vector for a deeper retrieval. It weighs distinctive matching terms, local context and filenames. This is query-time hybrid reranking with the existing embedding model. The caller option uses enclosing routine names in pair selection. All ranking options remain opt-in.

| Variant | Complete / 560 | Won / lost | Behavior / 185 | Pairs / 140 | MRR | Tokens | Median / p95 ms | Process peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Base|471|0 / 0|138|107|.5746|1348.5|17.02 / 25.93|2.11|
|Semantic|474|10 / 7|144|104|.5761|1357.5|16.75 / 22.68|2.02|
|Caller|480|10 / 1|140|115|.5793|1360.6|17.06 / 23.47|2.29|
|Both|483|20 / 8|146|112|.5807|1369.6|17.64 / 27.47|2.27|

The combined setting reached 385/460 and 98/100 on the two previous splits. The semantic option lost three pair cases. Prefer caller context alone for explicit pair queries. Direct timings are single passes across six indexes and can vary with load. Process peaks include the scoring tokenizer. The initial wider experiment is summarized in initial.json. The final per-query logs use the variant names as filenames.

## P3.5

The 100-query runtime set ran twice per client level, 200 requests per row, through the same concurrent client harness. The batch-size ceiling of eight applies to the embedding stage. Milvus remains serialized. The default ceiling stays one. Model inputs are split by token budget, with query prefixes preserved for E5. CPU covers the server process.

| Clients | QPS 1 / 8 | Median ms 1 / 8 | p95 ms 1 / 8 | CPU ms 1 / 8 | Complete 1 / 8 | Changed signatures / 200 |
|---|---:|---:|---:|---:|---:|---:|
|1|53.93 / 50.08|18.16 / 19.60|24.30 / 27.21|83.4 / 85.6|182 / 182|0|
|2|54.64 / 52.54|35.42 / 36.97|48.85 / 52.74|84.4 / 80.9|182 / 182|50|
|4|55.50 / 59.45|71.81 / 66.39|88.09 / 82.01|83.6 / 72.9|182 / 184|46|
|8|52.90 / 65.01|151.90 / 128.54|194.33 / 148.63|87.5 / 67.6|182 / 183|42|

At eight clients, mean context changed from 1354.97 to 1361.91 tokens. RSS snapshots were 1447 and 1006 MB. Quantized batched inference changed result content or ordering in 42 responses. These are differences from the corresponding unbatched query, not mismatched client identifiers. Batch quality is measured over repeated requests. The batch client uses the original ranking flags to isolate batching. For single clients or reproducible rankings leave the default unchanged.

## Frozen additional 100

After selecting the ranking implementation, freeze.py generated 25 prompts per category from 12 other CPython 3.13.13 modules. Source hashes and prompts were saved before scoring. The fixtures are disjoint from the previous source modules. Docstring prompts overlap source vocabulary and multiple prompts may refer to a shared function. This is a separate synthetic test with a ceiling effect. It does not estimate accuracy on real user requests.

| Variant | Complete / 100 | Any first | MRR | Tokens | Median ms |
|---|---:|---:|---:|---:|---:|
|Base|98|70|.7140|1308.5|23.69|
|Semantic|98|70|.7153|1320.2|24.80|
|Caller|100|84|.7778|1297.0|23.98|
|Both|100|84|.7792|1308.8|24.24|

Both gains are pairs. Behavior, calls and definitions each scored 25/25 before and after. The variants ran interleaved in a shared session while the test suite was active. Use the independent quality checks here and the earlier large sample for latency estimates. All 251 tests across 23 files passed with the local BGE-M3 model. Milvus Lite emitted a pkg_resources deprecation warning.

## Reproduction

Use the environment and temporary roots D and T from [the runtime protocol](../runtime/milvus/README.md), with the original 560-query fixtures and PYTHONPATH=src. Only use disposable copies. Run from the repository root with the virtual environment active and local Unix socket access. Create the p3 directory under T. For the watch comparison use the original 100, 1000 and 5000-file scale folders as the last three arguments to evaluation/runtime/watch_compare.py after the model path.

```sh
for v in base semantic caller both; do
  python evaluation/runtime/quality.py "$D" "$T" "$v" > "$T/p3/$v.jsonl"
done
python evaluation/runtime/socket_live.py "$D/bge" "$T/p3" > "$T/p3/final_live.jsonl"
python evaluation/runtime/milvus_scale.py "$T/p3" "$D/bge" > "$T/p3/final_scale.jsonl"
python evaluation/p3/batch.py "$D" "$T" > "$T/p3/batch.jsonl"
python evaluation/p3/freeze.py "$T/p3/holdout" > "$T/p3/queries.tsv" 2> "$T/p3/sources.txt"
diff evaluation/p3/queries.tsv "$T/p3/queries.tsv"
diff evaluation/p3/sources.txt "$T/p3/sources.txt"
python evaluation/p3/holdout.py "$T/p3/holdout" "$D/bge" > "$T/p3/holdout.jsonl"
python evaluation/p3/report.py "$T/p3"
```

[Aggregate quality results](results.json) · [Watch comparison](watch.jsonl) · [Scale](final_scale.jsonl) · [Live refresh](final_live.jsonl) · [Batch results](batch.jsonl)
