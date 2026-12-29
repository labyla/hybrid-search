# Reproduction

Run from the repository root with the project environment active, CPython 3.13.13 and the local BGE-M3 INT8 bundle. Prepare the original four corpora following [the profile benchmark](../profiles/REPRODUCE.md). Only the BGE-M3 copies and indexes are needed. Reusing the existing fresh BGE-M3 indexes gives a paired comparison with that benchmark. A rebuild may change quantized ranks.

The benchmark expects a temporary directory `d` with `bge/tokenizer.json`, `bge/model_quantized.onnx`, and the four fresh indexed projects in `bge-m3/{trees,p0,p1,p12}`. Place the model files outside the indexed roots. Prepare the new project in the same directory.

```sh
export PYTHONPATH=src
unset HYBRIDSEARCH_INDEX_PATH HYBRIDSEARCH_MODEL_DIR
python evaluation/navigation/prepare.py "$d/heldout"
python -m hybridsearch --project "$d/heldout" --model-dir "$d/bge" index --json
sh evaluation/navigation/benchmark.sh "$d" "$d/out"
```

The runner checks fingerprints of source bytes, relative paths and queries. The four earlier corpora use [the previous inputs](../profiles/inputs.json) and [agent translations](../profiles/english.tsv). The new questions and checksums are [queries.tsv](queries.tsv) and [inputs.json](inputs.json). The script only reads public fixtures and runs the local engine.

Run `python evaluation/navigation/report.py` to recalculate the archived summary without the model. Rows with setup_ms record the navigation map build and count directed cross-file call sites. Other rows include the variant, query ID, pass, times, path and inclusive line ranges, target ranks (zero when absent), and body sizes. The reference line text must occur in the returned body. No source code or absolute paths are logged.
