# HybridSearch

HybridSearch searches local Markdown and text files with dense embeddings,
BM25, or reciprocal rank fusion. Results include the source path and line range.
Docker is the recommended distribution. The Python wheel also supports
installations and API use outside Docker.

```mermaid
flowchart LR
    Client["CLI or Python API"] --> Engine["HybridSearch"]
    Files["Read-only source bind mount"] --> Engine
    Model["Read-only local model"] --> ONNX["ONNX Runtime CPU"]
    Engine --> ONNX
    Engine <-->|"Unix socket"| Lite["Temporary Milvus Lite process"]
    Lite --> Volume["Per-worktree index volume"]
    Engine --> Hits["Ranked passages and source metadata"]
```

[Architecture](docs/architecture.md)

## Docker quick start

1. Obtain the HybridSearch image and the independently released BGE-M3 INT8
   model archive. Verify and extract the model. [Distribution guide](docs/distribution.md)
2. Export the canonical root of a project or Git worktree, then derive its ID.
   On a host without Python, assign a unique stable ID for the worktree.
3. Set `HS_MODEL_DIR` to the extracted inner `model/` directory and pull or
   load the image before running Compose.

```sh
export HS_PROJECT_DIR=/absolute/path/to/notes
export HS_PROJECT_ID="$(python3 packaging/docker/project-id.py "$HS_PROJECT_DIR")"
export HS_MODEL_DIR=/absolute/path/to/bge-m3-int8/model
export HS_IMAGE=ghcr.io/labyla/hybrid-search:0.1.3

docker compose run --rm -T hybridsearch index --json
docker compose run --rm -T hybridsearch search "connection timeout" --mode hybrid
docker compose run --rm -T hybridsearch search "why did the connection fail?" --mode dense
docker compose run --rm -T hybridsearch search "statement_timeout" --mode bm25 --json
printf '%s\n' '["statement_timeout","connection timeout"]' |
  docker compose run --rm -T hybridsearch search-batch --input - --json
```

Compose runs one CLI command at a time and stores the index in a named volume.
Use the direct `docker run` example for BM25 without a model mount or for
running outside this repository. [Direct Docker commands and volume management](docs/distribution.md#run-with-docker) · [CLI reference](docs/cli.md)

## Python wheel and configuration

Install the wheel in a virtual environment on a supported platform. Use
`HybridSearch(project_dir=...)` from Python, or run the installed CLI.
A short search session reuses the database connection and holds the exclusive
index lock. [Wheel installation](docs/distribution.md#install-the-wheel) · [Python API](docs/python-api.md)

Set indexing rules, embedding options or native index paths in
`.hybridsearch.toml`. Container runs use paths visible inside the container.
Sources, the model and the derived index are local. Images and models can
be prepared on a connected computer and carried to an offline Docker host.
[Model and configuration reference](docs/local-models.md) · [Offline transfer](docs/distribution.md#transfer-to-an-offline-host)

## Platforms and benchmarks

The Docker images target Linux AMD64 and ARM64. Local validation used Docker
Desktop on Apple Silicon, with AMD64 running under emulation. The release
report tracks native Linux acceptance. The evaluation directory contains the
pinned MemSearch comparison, the English and Russian corpus, and the measured
latencies. [Release validation](docs/release-0.1.3.md) · [Benchmarks](evaluation/README.md)

## License

HybridSearch is distributed under the MIT License and is based on MemSearch
by Zilliz. Copyright (c) 2025 Zilliz Inc.
[MIT License](LICENSE) · [MemSearch](https://github.com/zilliztech/memsearch) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md)
