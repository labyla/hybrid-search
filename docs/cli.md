# Command line

Place global flags before the command.

```text
hybridsearch [--project DIR] [--index-path DIR] [--model-dir DIR] COMMAND

index [PATH ...] [--force] [--json]
status [--json]
search QUERY [--english-query TEXT] [--refresh] [--mode hybrid|dense|bm25] [--top-k N] [--symbols] [--links] [--rank-pairs] [--graph] [--adaptive] [--json]
search-batch --input FILE|- [--refresh] [--mode hybrid|dense|bm25] [--top-k N] [--symbols] [--links] [--rank-pairs] [--graph] [--adaptive] [--json]
expand CHUNK_HASH [--context-lines N | --section] [--json]
stats [--json]
reset [--yes] [--json]
rebuild [--json]
```

An agent may supply an English rendering of a behavior question with `--english-query`. This replaces the original wording in **one** lookup across all enabled channels. The agent provides the translation locally. Keep symbols, exception text and negation intact. For `search-batch`, send the chosen wording in each array entry.

```sh
hybridsearch search 'почему отклоняется пустой путь' --english-query 'why is an empty path rejected' --symbols --rank-pairs --top-k 5
```

Search defaults to hybrid mode and 10 results. An empty successful search returns an empty hits array. Scores use cosine similarity in dense mode, Milvus BM25 scores in BM25 mode and normalized RRF scores in hybrid mode. Treat scores from different modes as separate scales.

Run the examples from the project directory with `hybridsearch` on your `PATH`. BM25 can query the built index when the model path is unavailable. [Local model setup](local-models.md)

```sh
hybridsearch --model-dir /opt/models/bge-m3-int8 index --json
hybridsearch --model-dir /opt/models/bge-m3-int8 search "connection timeout" --mode hybrid --json
hybridsearch --model-dir /opt/models/bge-m3-int8 search "why does the connection fail?" --mode dense --json
hybridsearch search "statement_timeout" --mode bm25 --json
```

Index reads all configured roots when no paths are specified. Positional paths are relative to the shell's working directory and must stay within the configured roots. Rebuild uses all configured roots. CGI or other scripts can select a project and storage explicitly with the global flags. Use `reset --yes --json` for non-interactive cleanup of the derived index.

### Optional hybrid code navigation

These options require a build containing the code navigation changes. The published 0.1.4 image predates them. Check `hybridsearch search --help` before using them.

```sh
hybridsearch search 'parseConfig' --symbols --top-k 5 --json
hybridsearch search 'where is parseConfig called' --symbols --links --top-k 5 --json
hybridsearch search-batch --input queries.json --symbols --rank-pairs --top-k 5 --json
```

- `--symbols` promotes an exact case-sensitive declaration, direct use or test according to English or Russian wording. The best matching indexed row can enter even from outside the fused pool. Use rg for an exhaustive list.
- `--links` follows a direct call to a unique same-file or imported definition. Use at least two slots. Pair with `--symbols` and ask explicitly for a caller to anchor the pair. For a behavior query without a recognized name it considers calls in the first three hits. An unrelated call can displace useful evidence.
- `--rank-pairs` replaces first-match linking with bidirectional ranking. It implies `--links`. An explicit name can supply a candidate directly. Otherwise a resolved edge must have both evidence from a retrieved endpoint and a query term in the target name. A matching name can still be ambiguous. Use two or more slots.

Structural options check saved source digests. Changed, missing or unverifiable files get no structural matches. Tree-sitter can recover declarations outside syntax errors. Normal retrieval still sees the stored snapshot. Run with `--refresh` on changing projects. Include code extensions in `[indexing]`. No new persistent fields or rebuild are needed for the flags themselves.

Python uses the AST. With Tree-sitter disabled, JavaScript and TypeScript use line patterns for common declarations and named relative imports. Resolution is heuristic, without type inference, dynamic dispatch, complete scope tracking or full JS parsing. Verify the source. Structural promotions carry score 1.0, may tie, and take priority in returned order. Other hits keep normalized RRF scores. Every result keeps its original expandable chunk ID. [Independent retrieval measurements](../evaluation/p0/README.md)

### Python structure

Set `python_ast = true` under `[chunking]` in `.hybridsearch.toml` to pack Python declarations with decorators, split oversized groups with the existing overlap setting, and consider calls within 12 lines or in an overlapping function during linking. The default is false. Parsing failures use ordinary text chunks. This option changes the persistent index for all modes. Run `hybridsearch rebuild` after changing it. The query options above require no rebuild.

```sh
hybridsearch search 'where is parseConfig called' --symbols --rank-pairs --top-k 5 --json
```

[Comparison of all eight configurations](../evaluation/p1/README.md)

### Tree-sitter code navigation

Use a build containing the pinned grammar packages. Enable the parser in `.hybridsearch.toml` and include the desired source extensions. An explicit extensions list replaces the defaults.

```toml
[indexing]
extensions = ["md", "markdown", "txt", "js", "jsx", "ts", "tsx", "go", "java", "kt", "rs", "c", "h", "cpp", "hpp", "cs", "php"]

[chunking]
tree_sitter = true
```

```sh
hybridsearch rebuild
hybridsearch search 'where is parseConfig called' --symbols --rank-pairs --top-k 5 --json
```

The setting defaults to false. Rebuild existing indexes after toggling it. With a new index use `hybridsearch index`. Grammar selection uses the file suffix. JavaScript also covers mjs and cjs, TypeScript includes mts and cts, Kotlin includes kts and C++ includes cc, cxx, hh and hxx. Headers ending in h use C. Python keeps its separate `python_ast` setting. Other formats keep their previous splitters.

The parser packs adjacent declarations up to the configured size. Long groups use the usual text splitter. Files without recognized declarations use ordinary text chunks. Recovery skips error nodes, so incomplete programs and preprocessor macros may yield partial results. The parser runs locally without executing source or downloading grammars.

Use `--symbols` for named declarations and uses. With `--rank-pairs`, calls can be matched to unique definitions in the same file or through named relative imports in JS and TS. The search also considers nearby lines and overlapping routine spans. Resolution is syntactic. Overloads, receiver types, shadowing, external modules and dynamic dispatch can make links incomplete or incorrect. Check [the measured trade-offs](../evaluation/trees/README.md) before enabling this project-wide.

### Index freshness (0.1.4)

| Command | When to use it |
|---|---|
| `status --json` | Compare files with the active index without changing it or initializing ONNX. |
| `index` | Create or incrementally update the index without a query. |
| `search QUERY` | Read the existing index as is, even if files have changed. |
| `search QUERY --refresh` | Scan once, create or update as needed, then search under the same exclusive lock. |

Read `data.state` from `status --json`. A successful diagnostic can report
`fresh`, `stale`, `missing` or `incompatible`. An incomplete check reports
`unknown` with a partial envelope and exit 3. An index from 0.1.3 without source hashes can
report `unknown` even when its chunk IDs match. Run `index` or use
`--refresh` once to record hashes without rebuilding. File lists describe the checked
scope only. A rename appears as a deletion and an addition. A change to
configured roots, filters or chunking settings makes the index incompatible.
Changes in the contents of configured ignore files can move files into or
out of scope. When weights are available, the engine streams model files
to verify their digest without starting an ONNX session. With the model
unmounted it can check the configured model ID and source coverage, but
cannot verify the bytes of a future model mount.
See [how files are compared](architecture.md#freshness).

Use `--refresh` directly on changing projects. Both search commands keep
their normal JSON result shape. A failed or partial refresh returns no hits
and leaves stdout empty. Check stderr, fix the cause and retry. A refresh
never rebuilds an incompatible index. Check ownership and settings before
choosing an explicit `rebuild`. Creating an index or embedding new chunks
requires the local model even for a BM25 query. An up-to-date index supports
BM25 without model files.

### Batch search

`search-batch` takes a UTF-8 JSON array with at least one non-blank string. The mode and `--top-k` apply to every query. It validates the complete input, then holds the index lock while it searches the queries sequentially over one connection. The result order follows the input, including duplicate queries. Other operations on that index receive exit code 5 until the batch finishes.

```sh
hybridsearch search-batch --input queries.json --mode hybrid --refresh
printf '%s\n' '["statement_timeout", "таймаут подключения"]' | hybridsearch search-batch --input - --mode bm25
```

With `--refresh`, the index is checked and updated once for the entire batch after input validation. Batch search always emits JSON. `--json` is accepted for callers that pass it to other commands. If a query fails, the command exits with the usual error code and leaves stdout empty.

### Index locks

An active batch or Python search session holds the exclusive lock on that index. Other operations on the same index, including `status`, receive exit code `5`. Retry once the active batch or session has ended. Different project indexes can run concurrently, including when they share one local model directory. [Python session lifecycle](python-api.md#search-sessions)

## JSON

With `--json`, standard output contains a single UTF-8 object with `schema_version`, `status` and `data`. This schema version is 1. Status is `ok` or `partial`. Standard error carries diagnostics. A fatal failure leaves standard output empty.

| Command | Data fields |
|---|---|
| `status` | `state`, `indexing_changed` (boolean or null if unavailable), path arrays `added`, `modified`, `deleted`, `unchanged`, plus `failed_files`, `cleanup_skipped_roots` and `reason`. |
| `index`, `rebuild` | `indexed_chunks`, `total_files`, `indexed_files`, `failed_files`, `cleanup_skipped_roots`, `published`. File errors contain `path` and `error`. `published` is a boolean for rebuild and null for index. |
| `search` | `mode`, `hits`. Each hit contains `chunk_hash`, `source`, `heading`, `heading_level`, `start_line`, `end_line`, `content`, `score`. |
| `search-batch` | `mode`, `results`. Each entry contains the original `query` and a `hits` array with the same fields as `search`. |
| `expand` | `chunk_hash`, `source`, `heading`, `start_line`, `end_line`, `content`. |
| `stats` | `index_path`, `schema_version`, `model_id`, `dimension`, `indexed_chunks`, `indexed_sources`. |
| `reset` | `deleted` indicates whether an active index was cleared. |

Paths are absolute and line numbers are one-based and inclusive. Expand reads the current source and reports when the indexed fragment has changed. Importers should use the exit code and JSON fields as their contract. Diagnostic wording can evolve.

| Exit code | Meaning |
|---|---|
| 0 | Success, including empty results or resetting an already absent index |
| 1 | Operation failed, for example missing local weights, a missing source or a database I/O error |
| 2 | Invalid arguments or configuration |
| 3 | Partial index, rebuild or status (JSON report), or incomplete refresh (diagnostics on stderr only) |
| 4 | Index absent, incompatible or owned by another project |
| 5 | Index busy; retry after the current operation finishes |

### Indexing cache

Set `cross_file_batches = true` under `[embedding]` to group inputs by length and reuse vectors across files. By default indexing preserves per-file inference because quantized scores can change with batch composition. The cache key includes the embedding input after Markdown cleanup, the model ID, the model asset digest and the output dimension. A move or a line shift still updates stored paths and ranges. New chunk boundaries may require new embeddings. Existing indexes populate the cache gradually. Use `index --force` to recompute selected embeddings, including those already cached. A rebuild creates a new database and may reuse matching vectors.

Refresh still reads and hashes sources. A saved match for the source digest, layout, path and stored chunk IDs allows skipping parsing and splitting. The separate `status` command still checks the full layout. The report counts written chunks, including cache hits.

Treat `index-cache.sqlite3` in the index directory as private. It retains up to 100,000 recent entries including vectors from removed files and hashed layout markers. It stores no raw source text. To clear it, close all index clients and remove that cache file. The next update can repopulate it. If the cache is unavailable the regular per-file path remains usable.


## Cross-file navigation and adaptive results

Available on both `search` and `search-batch` in hybrid mode. The switches are independent and off by default. Neither changes the stored index format.

```sh
hybridsearch search 'show the call and definition of load_item' --symbols --graph --top-k 5
hybridsearch search 'definition of load_item' --symbols --adaptive --top-k 5
```

`--graph` enables pair ranking and builds a bidirectional map of imported calls and declarations for this session. Use `--symbols` for direct symbol promotion as well. Python supports module-qualified calls, absolute and relative imports, aliases and explicit re-exports. JavaScript and TypeScript support relative ES module imports including named, namespace and default bindings, and named re-exports. Only indexed sources whose content matches the index participate. Missing modules, ambiguous paths and import cycles can prevent resolution. No code is executed. The map is a syntax-based aid. Dynamic imports, type dispatch, package search paths, wildcard exports and complex scope shadowing are not reliably resolved. Use `expand` to verify evidence. Other languages retain existing local navigation.

`--adaptive` treats `--top-k` as a ceiling. It trims matching overlapping edge lines within a source and can omit fully covered chunks. With symbol or pair promotion it may also shorten a list when the query names an identifiable symbol. Without such evidence the full candidate count is retained before overlap trimming. The displayed start and end lines describe the returned excerpt. Its chunk hash still expands to the original indexed chunk. Shortening can hide relevant lower-ranked hits. Omit the option for full-depth checks. See [measurements and limitations](../evaluation/navigation/README.md).

### Optional P3 ranking

Both `search` and `search-batch` support two independent hybrid options. The daemon accepts them on each search.

* `--semantic` adds a deeper hybrid search for descriptive queries with at least three content terms. It reuses the query vector and compares the final two candidate positions using term rarity, proximity and file names. At depth five the first three original candidates survive this step. Symbol and pair promotion still runs afterwards. Short top-k limits may leave no protected positions. The English suffix rules are heuristic.
* `--caller-context` enables pair ranking and rewards matches to the enclosing routine. For local calls it uses the smallest recorded declaration span that contains the call. Use `--graph` for cross-file resolution. Missing or ambiguous owners limit the effect.

See the [P3 measurements](../evaluation/p3/README.md) for paired wins and losses.

See [version, update and rollback](distribution.md#updates-and-rollback).

## Local search daemon (experimental, Unix)

Use the source installation in a single host environment. Start with an indexed project and the same project, model and index options on each command.

```sh
hybridsearch daemon start --watch --idle-timeout 600
hybridsearch daemon status --json
hybridsearch search 'where is parse_config called?' --daemon --symbols --graph --adaptive --top-k 5
hybridsearch stats --performance --json
hybridsearch doctor --json
hybridsearch daemon stop
```

The optional process keeps one model and one locked search session per index. Concurrent clients queue for that session. Stop the process before running direct operations such as index, rebuild, expand or search-batch. Use `daemon serve` in the foreground to diagnose startup. The socket lives in an owner-only directory under /tmp. The 0.2.0 Docker wrapper runs daemon start in a named container per project and uses docker exec for clients. Keep the same index and model options until shutdown. Linux uses scan-based monitoring.

With `--watch`, macOS uses kqueue to observe source files, visited directories and configured ignore files. The daemon checks for events when a search or stats request arrives. It reconciles the snapshot at least once per 60 seconds of activity. Unsupported platforms, unavailable descriptors and more than 32,768 monitored paths trigger scan-based checks. Watch descriptors consume OS resources. A directory event may trigger a scan even for an unrelated file. The index stays open across refreshes. When the path set is unchanged, only modified files are submitted for indexing. Creation, deletion, rename and explicit refresh use a full reconciliation. Failures close the session and cause a full retry. The status fields `watch_backend`, `watch_descriptors`, `scans` and `store_reuses` expose this behavior.

Use `daemon start --batch-size 8` to combine up to eight concurrent embedding requests. The default is one. The daemon waits up to about one millisecond to collect a group, runs the model subject to its token budget and processes Milvus requests in order within that group. BM25 and explicit refresh bypass grouping. Quantized inference can return a different ranking depending on other queries in the same batch. Use the default when exact repeatability matters. Inspect `batches` and `batched_queries` via daemon status. Stop the old daemon before changing options.

Restart after configuration changes. Without this option, request a refresh explicitly via `search --daemon --refresh`. Idle expiry counts from the last successful search. Monitoring requests do not extend the timeout.

Profiling reports median and p95 over the last 1,000 successful server operations excluding queue time. Use `--no-profile` to skip latency samples. The model hit percentage counts reuse across successful embedding searches. RSS covers the server process only. CPU time is cumulative. The manifest timestamp tracks the last source manifest write. No query responses are cached.

Symbol and graph searches maintain a disposable navigation-v1.sqlite under the index directory. A cache hit still requires an in-scope file with the indexed digest. A body edit reuses unrelated module records. Module additions, deletions, changed definitions and re-exports can invalidate all resolved cross-file links. The first navigation query pays the build cost. Reset removes the derived map.

### Optional P4 strategies

These four experimental flags work on hybrid searches through the CLI, batch command, daemon and Python API. They are off by default. No embedding model changes or database rebuild are required.

* `--complete-pairs` enables graph and caller context. For a relation question it examines direct edges touching the ranked results. If the best supported edge has only one visible endpoint, the other endpoint is fetched from the same Milvus generation and the pair is kept within top-k. This cannot resolve dynamic dispatch or infer missing edges.
* `--functions` builds an additional in-memory term index from the verified routine spans on first use. It combines rare terms, routine header, filename and source evidence to nominate a matching line for a descriptive question. The line maps back to an indexed chunk. This is a sparse complement to the embedding channel. Languages without recognized spans receive no additional candidate. Source navigation indexes are dropped on refresh.
* `--auto` classifies relation, lookup, quoted literal and behavior queries with deterministic rules. It enables symbols, graph and caller context and overrides the semantic switch according to intent. A quoted literal uses BM25 results when available. It still runs the original hybrid search. No LLM is invoked.
* `--retry` requests a wider dense pool for weak descriptive results. It reuses the query vector and nominates a candidate only if it covers more distinct query concepts than the current best. Depth is capped at 40. The returned list is still bounded by top-k.

To reproduce the combined experiment with an existing index, use

```sh
hybridsearch search "where does the parser call its validation helper?" \
  --top-k 5 --symbols --graph --adaptive --caller-context --semantic \
  --complete-pairs --functions --auto --retry
```

[Evaluation and limitations](../evaluation/p4/README.md)
