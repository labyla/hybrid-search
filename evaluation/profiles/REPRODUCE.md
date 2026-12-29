# Reproduce the profile comparison

Run from the repository root in the project virtual environment. The recorded host used macOS arm64, CPython 3.13.13 and the CPU execution provider. Use the same package versions for the P0 fixture (requests 2.32.5, python-dotenv 1.2.1, pluggy 1.6.0 and sympy 1.14.0). The runner checks query and source hashes in [inputs.json](inputs.json).

Prepare one directory per model with tokenizer.json and model_quantized.onnx at its root. Keep unrelated files elsewhere. The tested BGE-M3 bundle is the existing packaged model. For Jina and E5 copy tokenizer.json and onnx/model_quantized.onnx from the pinned snapshots to the corresponding directory.

- [BGE-M3 INT8](../../packaging/model-manifest.json)
- [Jina V2 Base Code](https://huggingface.co/jinaai/jina-embeddings-v2-base-code/tree/516f4baf13dec4ddddda8631e019b5737c8bc250)
- [Multilingual E5 Small](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)

Set BGE, JINA and E5 to those absolute local paths. Start with a new temporary directory. The Tree-sitter preparation script fetches public source snapshots and verifies their checksums. The remaining steps run locally.

```sh
export PYTHONPATH=src
unset HYBRIDSEARCH_MODEL_DIR HYBRIDSEARCH_INDEX_PATH
d=$(mktemp -d)
for corpus in p0 p1 p12; do
    python "evaluation/$corpus/prepare.py" "$d/$corpus"
done
python evaluation/trees/prepare.py "$d"
mv "$d/full" "$d/trees"
python evaluation/profiles/prepare.py "$d" "$BGE" "$JINA" "$E5"
sh evaluation/profiles/benchmark.sh "$d"
```

Independent reruns can vary in latency and quantized ranks. To recompute the saved summary without models or Milvus use `python evaluation/profiles/report.py`. Each raw hit is a relative path with inclusive line bounds. Content, absolute paths and model weights are excluded.
