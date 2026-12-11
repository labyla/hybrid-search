# Upstream search baseline

The reference implementation is [MemSearch at 9cc2d70](https://github.com/zilliztech/memsearch/tree/9cc2d70ad467692cc32102b240724ada4e969969).
The corpus is eight original technical notes, with an equal mix of Russian and English queries for literal terms and semantic paraphrases. The relevance labels identify source line ranges. The corpus is a regression fixture. Model selection requires a separate, larger set of technical documents and queries.

## Preparation

On macOS ARM64, use Python 3.13 and the upstream lockfile. Install dependencies before the offline run. Keep one copy of the model outside the repository. The capture script builds a temporary upstream-compatible Hugging Face cache using symlinks to those files.

```sh
export UPSTREAM=/absolute/path/to/memsearch-checkout
export BASELINE_ENV=/absolute/path/to/temporary-baseline-venv
export MODEL_DIR=/absolute/path/to/shared/bge-m3-int8

UV_PROJECT_ENVIRONMENT="$BASELINE_ENV" uv sync --project "$UPSTREAM" \
  --locked --extra onnx --no-install-project --python 3.13

mkdir -p "$MODEL_DIR"
MODEL_URL=https://huggingface.co/gpahal/bge-m3-onnx-int8/resolve/2b34e84df040034d4b9eabb62383a87c18955822
curl --fail --location --output "$MODEL_DIR/model_quantized.onnx" "$MODEL_URL/model_quantized.onnx"
curl --fail --location --output "$MODEL_DIR/tokenizer.json" "$MODEL_URL/tokenizer.json"
```

The runner verifies both SHA-256 digests before loading the model. The checked-in JSON records the asset sizes, model revision, upstream lockfile digest, dependency versions, corpus digests and search settings.

## Independent reproduction

Run these commands from the HybridSearch repository. Each invocation creates a fresh database and exits after closing Milvus Lite. The macOS profile denies IP networking while allowing UNIX sockets, including the socket used by Milvus Lite. The runner checks for IP denial before inference.

```sh
PROFILE='(version 1) (allow default) (deny network* (remote ip)) (deny network-bind (local ip))'
/usr/bin/sandbox-exec -p "$PROFILE" "$BASELINE_ENV/bin/python" -B evaluation/upstream_baseline.py \
  --upstream "$UPSTREAM" --model-dir "$MODEL_DIR" \
  --output /private/tmp/hybridsearch-baseline-replay.json \
  --verify evaluation/baseline/upstream-9cc2d70-macos-arm64.json
```

The verifier checks chunk content and metadata, candidate membership and rank, and allows a score tolerance of `1e-6` and permutations within score ties. The script validates actual primary keys against the upstream algorithm, then records keys derived from paths relative to the fixture root so a checkout can be moved. Hybrid rankings go through the public upstream API. Dense and BM25 rankings come from individual Milvus queries against the same collection. Both k=5 and k=10 are captured because upstream RRF uses the requested result count as the depth of each channel.

`packaging/pipeline.sh ci OUT` compares the installed macOS ARM64 wheel against the historical JSON. Hosted macOS CI uses `packaging/pipeline.sh ci-runner OUT` to record pinned MemSearch on the same runner before comparing the wheel with the same verifier. GitHub Actions retains the runner's upstream capture as `macos-runner-baseline`.

## Reading the timings

| Key | Measured interval |
|---|---|
| `cold_cli_help` | Fresh process startup through successful help output and exit. |
| `cold_cli_hybrid_search` | Fresh process launch through one complete search and exit, including model and database setup. |
| `onnx_session_load` | ONNX Runtime session construction. Tokenizer setup and the model dimension probe are included in `initial_python_api_construction`. |
| `query_embedding` | Tokenization, ONNX inference and normalization for one query. |
| `milvus_lite_hybrid_search` | The store call for one hybrid request, including the existing collection check and RRF. |
| `warm_python_api_hybrid_search` | Complete requests through the same Python API instance after a warm-up pass. Each sample uses one query. |
| `initial_index`, `unchanged_index` | First full indexing pass and the immediate second pass with zero new fragments. |

Cold CLI denotes a new process. The operating system's file cache follows normal operation. Timings are descriptive and excluded from rank verification. The JSON reports peak RSS separately for the Python runner and its Milvus Lite child. Samples for CLI timings are taken after those RSS readings.
