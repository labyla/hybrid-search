# P0 code search evaluation

> Historical experiment. Some options below have been retired. The original runners, patches and setup instructions are archived separately in `hybridsearch-experiments.zip`. Recompute the saved metrics with `python3 evaluation/p0/report.py`. See [current search options](../../docs/cli.md#optional-hybrid-code-navigation).

Use `--symbols --links --top-k 5` for code navigation on this sample. Keep the existing defaults for general search. Increasing candidate depth alone lost two complete answers on balance. The highest completion MRR came from using both structural options at depth five. Depth 30 with links alone tied on Top-5 but ranked the required evidence lower.

## Design

[Protocol](PLAN.md) and [60 English and Russian queries](queries.tsv) fixed before implementation, separate from the original pilot. Each row gives the task type, query and required file and line references. These are manually authored source-based questions, not production logs. One mixed index contains 36 files and 304 chunks from Requests 2.32.5, python-dotenv 1.2.1, Pluggy 1.6.0 and SymPy 1.14.0 (iterables and its tests only). No JS or TS quality inference is supported. Baseline uses the same working tree including the earlier chunk overflow fix, with all new options disabled.

BGE-M3 INT8 ONNX CPU, Milvus Lite, Apple M4, macOS 15.6.1, Docker with 10 CPUs and 7.75 GiB. Three randomized passes with seed 277, 12 variants, 2,160 timed searches including fresh query embeddings. All target ranks were stable. The sample size is 60. Questions share files and code relationships.

## Warm session

K is per-channel and fused candidate depth. S promotes symbols by intent. L follows direct calls to definitions. All return at most five chunks. Top-1 and Top-5 count questions with **all** required anchors present by that rank, checking file, line range and actual stripped line text. Fifteen questions require two anchors. MRR averages the reciprocal of the last required rank, zero for incomplete results. Times are median and nearest-rank p95 over per-query medians. Session startup and the one-time structural scan (67–84 ms here) are excluded. Context is mean UTF-8 bytes per query, both snippet bodies and serialized hit arrays. This measures neither model tokens nor agent task completion.

| K | S | L | Top-1 | Top-5 | MRR | median ms | p95 ms | body B | JSON B |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 5 |  |  | 14 | 45 | 0.4314 | 21.903 | 34.195 | 7038 | 8372 |
| 5 | ✓ |  | 36 | 49 | 0.6808 | 22.892 | 33.531 | 7054 | 8376 |
| 5 |  | ✓ | 18 | 47 | 0.5053 | 22.996 | 34.463 | 7068 | 8387 |
| 5 | ✓ | ✓ | 36 | 50 | 0.6956 | 22.985 | 33.457 | 7059 | 8375 |
| 30 |  |  | 16 | 43 | 0.4408 | 22.816 | 33.728 | 7069 | 8404 |
| 30 | ✓ |  | 35 | 48 | 0.6672 | 23.056 | 33.187 | 7062 | 8383 |
| 30 |  | ✓ | 20 | 50 | 0.5469 | 22.428 | 31.884 | 7077 | 8394 |
| 30 | ✓ | ✓ | 35 | 49 | 0.6789 | 23.466 | 33.608 | 7065 | 8380 |
| 10 |  |  | 13 | 43 | 0.4078 | 23.04 | 32.933 | 7035 | 8370 |
| 20 |  |  | 15 | 44 | 0.435 | 23.328 | 36.995 | 7055 | 8392 |
| 50 |  |  | 16 | 43 | 0.4381 | 24.079 | 34.555 | 7070 | 8406 |
| 100 |  |  | 15 | 43 | 0.4297 | 24.017 | 36.261 | 7068 | 8404 |

The planned depth-30 sequence scored 45 → 43 → 48 → 49. Against baseline, depth 30 gained Q33 and Q53 but lost Q26, Q27, Q42 and Q56. Changing pool depth can reorder fused results even with the same output cap.

At depth five S alone added four complete answers, L alone added two, and together they added five net. The effects overlap. S + L gained Q3, Q6, Q30, Q33, Q47, Q51 and Q53 but lost Q58 and Q59. The paired bootstrap interval for the +8.33 percentage point difference was −1.67 to +18.33 points (5,000 query resamples). This includes zero and does not account for clustering by source or selection among variants. The median paired latency difference was +0.70 ms. Mean repeated exact-line bytes fell from 316 to 286, excluding newlines.

| Task | Baseline Top-5 | S + L Top-5 |
|---|---:|---:|
| Definition | 13/15 | 15/15 |
| Usage | 8/10 | 10/10 |
| Test | 10/10 | 10/10 |
| Behavior | 5/10 | 5/10 |
| Pair | 9/15 | 10/15 |

Across the first three groups Top-1 rose from 12/35 to 35/35. In Q47, adding links to symbols put the caller and definition of parse_variables in the first two slots. In Q58 a promotion from requests/structures.py displaced the needed header logic. In Q59 the name dotenv matched an unrelated IPython symbol. These are reasons to verify promotions and retain the opt-in controls.

## End-to-end CLI

Median seconds over three separate Compose invocations per cell, including startup, unchanged refresh and JSON output. Single search uses Q46. Batch uses all 60 in one process. Compare within each series. Host load varied and the shallow series resumed after an interruption. Small timing differences are inconclusive.

| Series | Variant | Single s | Batch s |
|---|---|---:|---:|
| cli | k30 | 3.238 | 4.716 |
| cli | k30-s | 3.353 | 4.830 |
| cli | k30-s-l | 3.406 | 5.359 |
| cli | k5 | 3.347 | 5.046 |
| cli-shallow | k5 | 3.451 | 4.269 |
| cli-shallow | k5-l | 3.484 | 4.504 |
| cli-shallow | k5-s | 3.872 | 6.609 |
| cli-shallow | k5-s-l | 3.389 | 4.415 |

## Reproduction

Run `python3 evaluation/p0/report.py | cmp - evaluation/p0/summary.json` from the repository root to verify the saved [summary](summary.json) against [raw runs](runs.jsonl). The CLI data are in [cli.jsonl](cli.jsonl) and [cli-shallow.jsonl](cli-shallow.jsonl). Group seconds by variant and batch flag within each file.
