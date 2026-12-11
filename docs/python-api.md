# Python API

```python
import asyncio

from hybridsearch import HybridSearch


async def main():
    with HybridSearch(project_dir=".", model_dir="/opt/models/bge-m3-int8") as engine:
        report = await engine.index()
        if report.failed_files:
            raise RuntimeError(report.failed_files)

        hits = await engine.search("connection timeout", mode="hybrid")
        if hits:
            print(engine.expand(hits[0]["chunk_hash"], context_lines=2).content)

        async with engine.search_session() as session:
            dense_hits = await session.search("why does the connection fail?", mode="dense")
            keyword_hits = await session.search("statement_timeout", mode="bm25")
            print(len(dense_hits), len(keyword_hits))


asyncio.run(main())
```

Constructor paths are relative to the chosen project unless absolute. The constructor also reads the project's TOML configuration. Model weights can live in one reusable directory shared by several projects.

| Method | Result |
|---|---|
| `await index(paths=None, *, force=False)` | An `IndexReport`. A path selection limits the operation; `None` uses all configured roots. Inspect `report.status` and `report.failed_files` for partial indexing. |
| `await search(query, *, mode="hybrid", top_k=10)` | A list of `SearchHit` dictionaries. Modes are `hybrid`, `dense` and `bm25`. An existing index can answer BM25 queries without model files. |
| `async with search_session() as session` | A `SearchSession` with the same `await session.search(...)` interface for a series of queries. |
| `expand(chunk_hash, *, context_lines=0, section=False)` | An `ExpandedText` record. Section mode applies to Markdown. The file is read from disk and a stale chunk is reported as an error. |
| `stats()` | An `IndexStats` record. |
| `reset()` | A boolean indicating whether an active database was cleared. |
| `await rebuild()` | An `IndexReport` with `published` indicating whether the replacement became active. |
| `close()` | Releases the cached ONNX model. The context manager calls this method automatically. |

`IndexUnavailableError` signals an absent, incompatible or foreign index. `IndexBusyError` signals a held index lock. Recoverable errors during a file scan appear in the report. I/O errors that abort the whole operation are raised.

The [CLI result field reference](cli.md#json) lists the same metadata used by the Python result types.

## Search sessions

Keep the session short and await each query before starting the next. The session holds the exclusive project index lock from entry to exit and uses one index generation and one Milvus Lite connection. Other calls targeting that index receive `IndexBusyError`, including calls through the same engine. The CLI reports exit code `5`. Separate project indexes can run concurrently. The embedding model is loaded on the first dense or hybrid request, so a BM25-only session works without model files.

Exit the context before indexing, rebuilding, or waiting for more requests. Context exit closes the connection and releases the lock, including on exceptions and cancellation. The engine can keep the model cached for later queries until `engine.close()`.
