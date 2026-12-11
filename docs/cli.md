# Command line

Place global flags before the command.

```text
hybridsearch [--project DIR] [--index-path DIR] [--model-dir DIR] COMMAND

index [PATH ...] [--force] [--json]
search QUERY [--mode hybrid|dense|bm25] [--top-k N] [--json]
search-batch --input FILE|- [--mode hybrid|dense|bm25] [--top-k N] [--json]
expand CHUNK_HASH [--context-lines N | --section] [--json]
stats [--json]
reset [--yes] [--json]
rebuild [--json]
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

### Batch search

`search-batch` takes a UTF-8 JSON array with at least one non-blank string. The mode and `--top-k` apply to every query. It validates the complete input, then holds the index lock while it searches the queries sequentially over one connection. The result order follows the input, including duplicate queries. Other operations on that index receive exit code 5 until the batch finishes.

```sh
hybridsearch search-batch --input queries.json --mode hybrid
printf '%s\n' '["statement_timeout", "таймаут подключения"]' | hybridsearch search-batch --input - --mode bm25
```

Batch search always emits JSON. `--json` is accepted for callers that pass it to other commands. If a query fails, the command exits with the usual error code and leaves stdout empty.

### Index locks

An active batch or Python search session holds the exclusive lock on that index. Other processes that search, index, rebuild, expand, reset or request stats against it receive exit code `5`. Retry once the active batch or session has ended. Different project indexes can run concurrently, including when they share one local model directory. [Python session lifecycle](python-api.md#search-sessions)

## JSON

With `--json`, standard output contains a single UTF-8 object with `schema_version`, `status` and `data`. This schema version is 1. Status is `ok` or `partial`. Standard error carries diagnostics. A fatal failure leaves standard output empty.

| Command | Data fields |
|---|---|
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
| 3 | Partial index or rebuild, with a report on stdout in JSON mode |
| 4 | Index absent, incompatible or owned by another project |
| 5 | Index busy; retry after the current operation finishes |
