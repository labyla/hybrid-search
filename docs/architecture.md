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
    Scan --> Chunk["Read once, hash source bytes and calculate chunks and IDs"]
    Chunk --> Compare["Compare with existing IDs for the source"]
    Compare -->|New or forced| Embed["Embed chunks in batches"]
    Compare -->|No new chunks| Stale
    Embed --> Upsert["Write successfully embedded batches"]
    Upsert --> Stale["Delete stale chunk IDs for the source"]
    Stale --> Reconcile["Reconcile deleted sources under fully scanned roots"]
    Reconcile --> Hashes["Atomically save changed source hashes for this generation"]
    Hashes --> New{"New or replacement generation?"}
    New -->|"No"| Report["Return report and unlock"]
    New -->|"Yes"| Verify["Reopen database and verify row count"]
    Verify --> Publish["Publish current.json with atomic replacement"]
    Publish --> Report
```

Markdown retains its indexed content for BM25. Its HTML comments are removed from text supplied to the embedder. A partial rebuild leaves the previous generation active. Incremental indexing can report per-file failures, and deleted-source cleanup is limited to fully examined selections. A successful rebuild may temporarily use disk space for both generations.

## Freshness

The scanner applies the same roots, include and exclude patterns, ignore files
and protections for `status`, `index` and refresh. Each operation reads eligible
files, including untracked files. A matching size and timestamp cannot prove
that a file is unchanged. SHA-256 covers the original bytes, including text
that produces no chunks. The engine also checks actual stored chunk IDs so
an interrupted write can be reconciled on the next pass.

Each generation can have an `index-<id>.sources.json` map alongside its database.
Schema-1 indexes from 0.1.3 have only chunk IDs. Until the first update records
hashes, differences that left those IDs unchanged cannot be reconstructed,
and files with no stored chunks appear new. Without saved hashes, matching chunk IDs alone yield `unknown`.
Reading status never backfills hashes. An update reuses matching chunks and preserves the active generation.

The lock serializes index operations. It cannot freeze the source tree.
The scanner checks file identity, size and change time around processing.
Detected races or read failures make the check incomplete. Edits after a
file's last check can still require another refresh.

## Search

```mermaid
flowchart LR
    Query["Validated query or batch"] --> Lock["Acquire project lock"]
    Lock --> Refresh{"Refresh requested?"}
    Refresh -->|Yes| Update["Check compatibility and run one incremental pass"]
    Update -->|Failed or incomplete| Error["Release lock without results"]
    Update -->|Success| Mode{"Mode per query"}
    Refresh -->|No| Mode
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
        opt Refresh requested
            Session->>Index: Check settings and scan once for the session
            Session->>Lite: Update changed chunks or build and verify a missing index
            break Refresh failed
                Session->>Lite: Close any open connection
                Session->>Index: Release lock
                Session-->>Caller: Error without search results
            end
        end
        loop Each sequential query
            Caller->>Session: search
            opt Dense or hybrid
                Session->>Session: Check cached or newly loaded model
            end
            opt Connection not open yet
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

An ordinary session opens the store on its first valid query. Refresh opens it at entry and retains the connection for the queries. A newly built database is reopened for the row-count check and that verified connection is reused. A batch uses one session, and a single search uses a session scoped to that call. The engine can keep an ONNX model cached after the database is closed. [Python API](python-api.md)
