# Model files and project settings

Prepare the ONNX weights and `tokenizer.json` before indexing. Keep any external data referenced by the ONNX graph in the same model bundle. Use a dedicated directory for the bundle so that file changes can be checked against the index's stored model digest. One shared directory can serve several projects and their separate databases.

```toml
[embedding]
model_dir = "/opt/models/bge-m3-int8"
model_id = "gpahal/bge-m3-onnx-int8"
model_file = "model_quantized.onnx"
batch_size = 32

[index]
path = ".hybridsearch/index"

[indexing]
roots = ["docs", "notes"]
extensions = [".md", ".markdown", ".txt", ".log"]
include = ["**/*.md", "**/*.txt", "**/*.log", "**/*.markdown"]
exclude = ["generated/**", "*.draft.md"]
ignore_files = [".gitignore"]

[chunking]
max_chunk_size = 1500
overlap_lines = 2
```

Put this in `.hybridsearch.toml` at the project root. `~/.config/hybridsearch/config.toml` provides user defaults. Project TOML takes precedence over user TOML. `HYBRIDSEARCH_MODEL_DIR` and `HYBRIDSEARCH_INDEX_PATH` override TOML paths, and explicit CLI or API arguments have highest priority. Relative TOML paths resolve from the project directory.

The default extensions are Markdown and TXT. The scanner skips hidden paths, Git internals, the index directory, the configured model directory and common credentials and key files. Use `extensions` and the root-relative gitignore-style `include` and `exclude` lists to narrow the selection or add another text extension. `exclude` takes precedence over inclusion. Opt in to repository ignore files with `ignore_files`. Explicit file selections use the same protections. File symlinks are accepted only when their canonical target stays inside a configured root. Directory traversal skips symlinks. The reader skips binary files and handles a small number of malformed UTF-8 bytes with replacement characters.

The ONNX loader expects a pre-pooled `dense_vecs` or `sentence_embedding` output or `last_hidden_state` suitable for CLS pooling. See the [baseline setup](../evaluation/baseline/README.md) for the exact BGE-M3 INT8 revision and preparation commands. Asset preparation is separate from application runs. Changing the model or settings that affect the stored index requires `hybridsearch rebuild`.

For the versioned model archive, point `model_dir` at its inner `model/`
directory. The manifest and license belong beside that directory and are kept
outside the index's model fingerprint. [Model distribution](distribution.md#model-archive)
