# Model files and project settings

Prepare the ONNX weights and `tokenizer.json` before indexing. Keep any external data referenced by the ONNX graph in the same model bundle. Use a dedicated directory for the bundle so that file changes can be checked against the index's stored model digest. One shared directory can serve several projects and their separate databases.

```toml
[embedding]
model_dir = "/opt/models/bge-m3-int8"
profile = "bge-m3"
model_file = "model_quantized.onnx"
batch_size = 32
token_budget = 1536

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
python_ast = false
tree_sitter = false
overlap_lines = 2
```

Put this in `.hybridsearch.toml` at the project root. `~/.config/hybridsearch/config.toml` provides user defaults. Project TOML takes precedence over user TOML. `HYBRIDSEARCH_MODEL_DIR` and `HYBRIDSEARCH_INDEX_PATH` override TOML paths, and explicit CLI or API arguments have highest priority. Relative TOML paths resolve from the project directory.

At a forced line break, `overlap_lines` is an upper bound. Only whole trailing lines that fit with the next line are carried forward. Use `expand --context-lines` for context across a split. After upgrading from 0.1.4, run `hybridsearch index` with the model available before relying on stored ranges. The index schema is unchanged. Changed chunk IDs are refreshed incrementally, which can take time for large journals. Search again to obtain current IDs. The same refresh is needed after rolling back.

The default extensions are Markdown and TXT. See [Tree-sitter](cli.md#tree-sitter-code-navigation) for source extensions and the required rebuild. The scanner skips hidden paths, Git internals, the index directory, the configured model directory and common credentials and key files. Use `extensions` and the root-relative gitignore-style `include` and `exclude` lists to narrow the selection or add another text extension. `exclude` takes precedence over inclusion. Opt in to repository ignore files with `ignore_files`. Explicit file selections use the same protections. File symlinks are accepted only when their canonical target stays inside a configured root. Directory traversal skips symlinks. The reader skips binary files and handles a small number of malformed UTF-8 bytes with replacement characters.

## Embedding profiles

Set `[embedding].profile` and point `model_dir` at the matching local assets. A profile controls preprocessing and supplies a default model ID. An explicit `model_id` overrides that label. Neither setting downloads weights. Check the directory override from the CLI or environment when switching profiles. Use a separate `--index-path` per model or run `hybridsearch rebuild` before searching. A different profile invalidates matching cache entries even with a custom model ID. The original default keeps its existing index fingerprint.

| Profile | Tested ONNX bundle | Max input tokens | Pooling of last_hidden_state | Input convention |
|---|---|---:|---|---|
| `bge-m3` (default) | gpahal/bge-m3-onnx-int8 | 8192 | CLS | Unmodified |
| `jina-code` | jinaai/jina-embeddings-v2-base-code | 8192 | Masked mean | Unmodified |
| `e5-small` | Xenova/multilingual-e5-small | 512 | Masked mean | `query: ` for searches and `passage: ` for documents |

The loader prefers pre-pooled `dense_vecs` or `sentence_embedding` when provided and L2-normalizes all outputs. The two alternative profiles check the output dimension at startup. E5 truncates long input **for embedding only**. Keyword matching and displayed text retain the whole chunk.

`batch_size` caps the number of inputs. Within each batch, `token_budget` caps the number of padded tokens (longest encoded input times row count). An individual input above budget runs alone up to the profile limit. The limit controls padding and cannot guarantee a particular RAM ceiling. Adjust either limit without rebuilding. Quantized vectors can vary slightly across batch layouts.

For reproducible model revisions, comparison scripts and results, see [profile evaluation](../evaluation/profiles/README.md).

 See the [baseline setup](../evaluation/baseline/README.md) for the exact BGE-M3 INT8 revision and preparation commands. Asset preparation is separate from application runs. Changing the model or settings that affect the stored index requires `hybridsearch rebuild`.

For the versioned model archive, point `model_dir` at its inner `model/`
directory. The manifest and license belong beside that directory and are kept
outside the index's model fingerprint. [Model distribution](distribution.md#model-archive)
