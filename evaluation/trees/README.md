# Tree-sitter retrieval experiment

[Frozen design](PLAN.md) · [100 queries](queries.tsv) · [Upstream paths and SHA-256 digests](sources.json) · [Raw ranks](raw/runs.jsonl) · [Summary](summary.json)

## Scope and controls

The held-out sample consists of ten non-Python files from different tagged releases, with no files or questions from earlier evaluations. English and Russian questions were written from the sources. The targets were frozen before product integration. Each language contributes two definition lookups, two uses, three caller/definition pairs and three behavior questions. The 130 required anchors are present in both chunk layouts. This is a deliberately code-navigation-heavy test, with one file per language. It cannot establish performance on whole applications, cross-file resolution or agent task success.

All variants use BGE-M3 INT8 on CPU, Milvus Lite, hybrid search, symbol promotion, ranked pairs and a five-chunk cutoff. The baseline uses the previous JS/TS line heuristics and ordinary text chunks for these ten files. The navigation-only diagnostic injects a Tree-sitter CodeIndex into the same session and keeps the baseline chunks. The full configuration enables `[chunking] tree_sitter = true` and uses its own rebuilt index. It combines structural navigation with declaration-based chunks. The intermediate variant is an internal measurement control.

Three randomized passes over the same tasks give 900 timed searches. Each embeds the original query afresh. Baseline and navigation-only queries are interleaved. The full index runs in a separate process and the order of the two layouts is reversed on the second pass. Index size and the time to prepare a navigation map are recorded separately. Warm wall time excludes index creation, model initialization, map preparation, scoring and token counting. Compute the median of three trials per question and then median and nearest-rank p95 across questions.

Top-1 and Top-5 count questions with all required anchors in range. Match the file, line interval and actual stripped line in the returned body. MRR uses the reciprocal rank of the last required anchor, zero if incomplete. Quality uses the first pass. Returned context averages the sum of unpadded BGE-M3 tokens without special tokens and UTF-8 bytes over the five bodies. This excludes metadata, follow-up reads and agent-specific tokenization. Paired intervals use 5,000 bootstrap resamples by query. Shared files and correlated questions limit interpretation.

## Sources

Each row identifies a source snapshot in the mixed index. To fetch the exact files use the manifest.

- [golang/go · path.go](https://github.com/golang/go/blob/go1.23.0/src/path/path.go)
- [apache/commons-lang · BooleanUtils.java](https://github.com/apache/commons-lang/blob/rel/commons-lang-3.17.0/src/main/java/org/apache/commons/lang3/BooleanUtils.java)
- [rust-lang/rust · parse.rs](https://github.com/rust-lang/rust/blob/1.82.0/library/core/src/num/dec2flt/parse.rs)
- [madler/zlib · gzread.c](https://github.com/madler/zlib/blob/v1.3.1/gzread.c)
- [open-source-parsers/jsoncpp · json_writer.cpp](https://github.com/open-source-parsers/jsoncpp/blob/1.9.6/src/lib_json/json_writer.cpp)
- [dotnet/runtime · Path.cs](https://github.com/dotnet/runtime/blob/v8.0.0/src/libraries/System.Private.CoreLib/src/System/IO/Path.cs)
- [symfony/string · AbstractUnicodeString.php](https://github.com/symfony/string/blob/v7.2.0/AbstractUnicodeString.php)
- [JetBrains/kotlin · Strings.kt](https://github.com/JetBrains/kotlin/blob/v2.0.0/libraries/stdlib/src/kotlin/text/Strings.kt)
- [microsoft/TypeScript · semver.ts](https://github.com/microsoft/TypeScript/blob/v5.6.3/src/compiler/semver.ts)
- [axios/axios · utils.js](https://github.com/axios/axios/blob/v1.7.7/lib/utils.js)

## Results

| Configuration | Top-1 | Top-5 | MRR | Median ms | p95 ms | Setup ms | Tokens | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous navigation | 38 | 77 | 0.5487 | 70.783 | 96.725 | 4.9 | 2211 | 7153 |
| Tree-sitter navigation only | 44 | 81 | 0.5982 | 72.296 | 119.262 | 125.965 | 2218 | 7165 |
| Tree-sitter and structural chunks | 47 | 87 | 0.6347 | 72.347 | 118.423 | 80.643 | 1812 | 5832 |

The setup column is median navigation preparation per session. The old layout contains 210 chunks and the new layout contains 263 chunks.

| Group | Tasks | Baseline Top-5 | Navigation Top-5 | Full Top-5 |
|---|---:|---:|---:|---:|
| definition | 20 | 20 | 20 | 20 |
| usage | 20 | 15 | 16 | 19 |
| pair | 30 | 19 | 22 | 25 |
| behavior | 30 | 23 | 23 | 23 |
| go | 10 | 5 | 6 | 9 |
| java | 10 | 7 | 8 | 8 |
| rs | 10 | 8 | 9 | 9 |
| c | 10 | 7 | 7 | 7 |
| cpp | 10 | 9 | 10 | 9 |
| cs | 10 | 9 | 9 | 10 |
| php | 10 | 9 | 9 | 8 |
| kt | 10 | 7 | 7 | 8 |
| ts | 10 | 9 | 9 | 10 |
| js | 10 | 7 | 7 | 9 |

| Top-5 comparison | Gained | Lost | 95% interval, percentage points | Paired median ms |
|---|---:|---:|---|---:|
| nav vs base | 4 | 0 | [1.0, 8.0] | 2.196 |
| full vs base | 15 | 5 | [1.0, 19.0] | 2.437 |
| full vs nav | 11 | 5 | [-2.0, 14.0] | 1.718 |

## Interpretation and limitations

For calls and definitions the full configuration recovered both ends of Go Q6 (Clean in Join) and C++ Q45 (doesAnyCharRequireEscaping). On C++ Q47, navigation alone ranked both anchors together first, while the full layout missed both. The layout changed which evidence was retrieved. Behavior search changed on eight questions, with four gains and four losses. Each ten-question language slice is too small to rank languages.

The two initial Compose index builds took 242.90 s and 325.52 s including startup and embedding. These are single observations on a shared host. Local tests overlapped part of the second build. Warm latency excludes setup. Before each trial the freshness check re-chunks the corpus, loading grammars in the full configuration. Navigation-only loads them on first map construction. Setup costs are therefore descriptive and should not be used as cold-start comparisons. The full parser also adds work during refresh. Reuse sessions or batch queries where possible.

Parsing is local and syntactic. One C file uses preprocessor macros that produce recoverable error nodes. Isolated nodes can be skipped. Matching a receiver method by name cannot prove that the local definition is the runtime target. Use source inspection for confirmation.

[Reproduction instructions](REPRODUCE.md)

Across the three passes the target ranks were stable for all 300 task and configuration combinations. Compared with baseline, the full configuration reduced mean returned tokens by 18.0% and raised median warm latency by 2.2%. Warm p95 increased by 22.4%. The source build enables this layout per project. The installed release remains unchanged.
