# Contributing to HybridSearch

Use Python 3.13. Release validation runs on native Linux AMD64 and ARM64 Docker engines. The installed wheel retains its independent macOS ARM64 baseline check.

```sh
uv sync --locked
uv run ruff check src tests evaluation packaging
uv run ruff format --check src tests evaluation packaging
uv run pytest
```

Set `HYBRIDSEARCH_TEST_MODEL_DIR` to a prepared BGE-M3 INT8 model bundle to include real ONNX integration tests. See [the baseline instructions](evaluation/baseline/README.md) for the immutable revision and offline profile.

Before changing indexing or ranking, compare all three search modes against the pinned upstream baseline. Keep changes to chunk IDs, schema, analysis and embedding processing independently reviewable. Preserve the MIT notice and attribution to Zilliz.

Use the Docker pipeline to validate each built image, including a same-runner
comparison with MemSearch. [Release procedure](docs/distribution.md)
