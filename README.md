# HybridSearch

HybridSearch searches local code, Markdown and text files with dense embeddings,
BM25, or reciprocal rank fusion. Results include the source path and line range.
Docker is the recommended distribution. The Python wheel also supports
installations and API use outside Docker.

```mermaid
flowchart LR
    subgraph Host
        Wrapper["Bash CLI and settings"]
        Files["Project files"]
    end
    Wrapper -->|Run| Engine
    Files -->|Read-only| Engine
    subgraph Container["Offline container from the published image"]
        Engine["HybridSearch"] -->|New chunks or query vectors| ONNX["ONNX Runtime"]
        Engine -->|Check or refresh| Sources["Source hashes and chunk IDs"]
        Engine <-->|Unix socket| Lite["Milvus Lite"]
    end
    Model["Shared volume per model revision"] -->|Read-only| ONNX
    Lite <-->|Read-write| Volume["Index volume per worktree"]
    Sources --> Volume
```

[Architecture](docs/architecture.md) · [Build from source for development](docs/distribution.md#build-from-source-developers)

## Installation

Use Bash on Linux, macOS or Windows via WSL2 with a running Docker engine.
The installer pulls the pinned HybridSearch 0.2.0 image and prepares one
shared Docker volume per BGE-M3 INT8 revision. Docker must support volume
subpaths. Installation requires no host Python, Compose or sudo.

```sh
curl -fsSL https://raw.githubusercontent.com/labyla/hybrid-search/main/install.sh | bash
```

The command goes in `~/.local/bin`. If needed, run
`export PATH="$HOME/.local/bin:$PATH"` in your shell.

Upgrading from the earlier Bash installer? Rerun it with the same
installation directory. It imports the verified bundle, keeps the original
files and reuses existing index volumes. [Migration and custom models](docs/distribution.md#model-volumes)

## Updates

From 0.2.0, use `hybridsearch version` and `hybridsearch update --check`.
See [updates and rollback](docs/distribution.md#updates-and-rollback) and
[retrieval measurements](evaluation/p4/README.md).

## Quick Start

From your project directory, index the files and run a hybrid search.

```sh
hybridsearch index
hybridsearch search "connection timeout"
```

Indexing and search run offline. Each project or Git worktree has its own index
volume.

### Freshness checks

```sh
hybridsearch search "connection timeout" --refresh --json
hybridsearch search-batch --input queries.json --refresh
hybridsearch status --json
```

Use `--refresh` on changing projects. It creates a missing index or updates
changed chunks once before searching. Use plain `search` to query an existing
index without scanning. Run `status` for diagnosis alone, or `index` to
update without searching. No separate check is needed before `--refresh`.

[Installer options and path mapping](docs/distribution.md#bash-installer) · [CLI reference](docs/cli.md) · [Direct Docker and Compose](docs/distribution.md#run-with-docker)

## Agent Skills

The [HybridSearch skill](skills/hybridsearch/SKILL.md) helps agents choose a
search mode, batch related queries and verify passages against local files.
After [installing the CLI](#installation), copy the `skills/hybridsearch/`
folder into your agent's configured skills directory and reload its skills.
If your agent accepts instruction files directly, point it to that `SKILL.md`.

## Python wheel and configuration

Install the wheel in a virtual environment on a supported platform. Use
`HybridSearch(project_dir=...)` from Python, or run the installed CLI.
A short search session reuses the database connection and holds the exclusive
index lock. [Wheel installation](docs/distribution.md#install-the-wheel) · [Python API](docs/python-api.md)

Set indexing rules, embedding options or native index paths in
`.hybridsearch.toml`. Container runs use paths visible inside the container.
Sources, the model and the derived index are local. Images and models can
be prepared on a connected computer and carried to an offline Docker host.
HybridSearch 0.2.0 supports BGE-M3, Jina Code and E5 Small [profiles](docs/local-models.md#embedding-profiles) with token-limited batches. Use matching local ONNX assets. The published 0.1.4 image predates these settings. See [the 360-question comparison](evaluation/profiles/README.md) for indexing, agent-written English searches and experimental model fusion.

[Model and configuration reference](docs/local-models.md) · [Offline transfer](docs/distribution.md#transfer-to-an-offline-host)

Version 0.2.0 includes optional [Tree-sitter code navigation](docs/cli.md#tree-sitter-code-navigation) for ten languages. The published 0.1.4 artifacts predate this feature.

The 0.2.0 CLI also supports [cross-file navigation and adaptive excerpts](docs/cli.md#cross-file-navigation-and-adaptive-results). See [the 100 new and 360 previous tasks](evaluation/navigation/README.md) for the effect of each option.

## Platforms and benchmarks

The Docker images passed native CI on Linux AMD64 and ARM64. The Python wheel
is also tested on macOS 15 ARM64. The evaluation directory contains the pinned
MemSearch comparison, the English and Russian corpus, and the measured
latencies. [Release validation](docs/release-0.1.3.md) · [Benchmarks](evaluation/README.md)

## License

HybridSearch is distributed under the MIT License and is based on MemSearch
by Zilliz. Copyright (c) 2025 Zilliz Inc.
[MIT License](LICENSE) · [MemSearch](https://github.com/zilliztech/memsearch) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md)
