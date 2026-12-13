# Architecture

## System

```mermaid
flowchart TB
    subgraph Host
        Sources["Authoritative project files"]
        Installer["install.sh"] --> Wrapper["Bash wrapper with pinned settings"]
    end
    Image["Docker image with HybridSearch and runtime dependencies"] --> Setup["Temporary setup container"]
    Installer -->|Verified archive or previous host bundle| Setup
    Setup -->|Validate and publish ready directory| Assets["Shared Docker model volume per revision"]
    Database["One named volume per worktree"]
    subgraph Container["Offline command container"]
        CLI["Click CLI"] --> Core["HybridSearch"]
        Settings["Project TOML and path settings"] --> Core
        Scan["Scanner, admission policy and chunker"] --> Core
        Core --> ONNX["ONNX Runtime CPU and tokenizers"]
        Core --> Project["ProjectIndex lock and current.json"]
        Core --> Store["MilvusStore and PyMilvus"]
        Store <-->|"Unix socket in /tmp"| Native["Temporary Milvus Lite process"]
    end
    Wrapper -->|Run one command| CLI
    Image -->|Start isolated runtime| CLI
    Sources -->|"Read-only mount"| Scan
    Assets -->|"ready/model mounted read-only at /model"| ONNX
    Project -->|"Select active generation"| Database
    Native --> Database
```

Source files are authoritative. The index stores derived passages, source metadata and embeddings. Each project or Git worktree has its own index directory. Its manifest records the owner, active generation, schema, indexing settings, model digest and dimensions. All worktrees using a revision share its model volume. Only the installer writes to it. The manifest, license and notice sit beside `ready/model`, so the embedding digest covers exactly the original relative filenames and bytes. An explicit host model uses a read-only bind mount instead. A native Python API instance uses the same engine and lifecycle, with a native index directory. [Container paths and permissions](distribution.md#paths-permissions-and-locking) [Pinned MemSearch reference](../evaluation/baseline/README.md)

## Indexing

```mermaid
flowchart TD
    Start["Index paths or rebuild roots"] --> Lock["Acquire project lock"]
    Lock --> Plan["Read manifest and verify the configured model"]
    Plan --> Scan["Walk selected paths and apply file policy"]
    Scan --> Chunk["Read text and calculate chunks and IDs"]
    Chunk --> Compare["Compare with existing IDs for the source"]
    Compare --> Embed["Embed new or forced chunks in batches"]
    Embed --> Upsert["Write successfully embedded batches"]
    Upsert --> Stale["Delete stale chunk IDs for the source"]
    Stale --> Reconcile["Reconcile deleted sources under fully scanned roots"]
    Reconcile --> New{"New or replacement generation?"}
    New -->|"No"| Report["Return report and unlock"]
    New -->|"Yes"| Verify["Reopen database and verify row count"]
    Verify --> Publish["Publish current.json with atomic replacement"]
    Publish --> Report
```

Markdown retains its indexed content for BM25. Its HTML comments are removed from text supplied to the embedder. A partial rebuild leaves the previous generation active. Incremental indexing can report per-file failures, and deleted-source cleanup is limited to fully examined selections. A successful rebuild may temporarily use disk space for both generations.

## Search

```mermaid
flowchart LR
    Query["Validated query and mode"] --> Mode{"Mode"}
    Mode -->|"BM25"| Keyword["BM25 search over content"]
    Mode -->|"Dense or hybrid"| Model["Check model identity and dimension"]
    Model --> Vector["Create query embedding"]
    Vector -->|"Dense"| Cosine["Dense FLAT search with COSINE"]
    Vector -->|"Hybrid"| Both["Dense COSINE and BM25"]
    Both --> Fusion["Reciprocal rank fusion"]
    Keyword --> Results["Ranked hits and source metadata"]
    Cosine --> Results
    Fusion --> Results
```

All branches use the selected generation. Scores have mode-specific meanings. The CLI and Python API expose the same three modes. [CLI reference](cli.md)

## Search session lifecycle

```mermaid
sequenceDiagram
    participant Caller
    participant Session as SearchSession
    participant Index as ProjectIndex
    participant Lite as Milvus Lite
    Caller->>Session: Enter session context
    Session->>Index: Acquire exclusive lock and select generation
    alt Another operation holds the lock
        Index-->>Caller: IndexBusyError, CLI code 5
    else Session owns the lock
        loop Each sequential query
            Caller->>Session: search
            opt Dense or hybrid
                Session->>Session: Check cached or newly loaded model
            end
            opt First valid query
                Session->>Lite: Open database and load collection
            end
            Session->>Lite: Execute selected search
            Lite-->>Caller: Ranked hits
        end
        Caller->>Session: Exit normally, raise, or cancel
        opt Connection was opened
            Session->>Lite: Close client and stop temporary process
        end
        Session->>Index: Release lock
    end
```

An explicit session fixes the active generation at entry and opens the store on its first valid query. It holds the lock until exit. A batch uses one session, and a single search uses a session scoped to that call. The engine can keep an ONNX model cached after the database is closed. [Python API](python-api.md)
