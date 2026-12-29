#!/bin/sh
# From the repository root, use a fresh temporary directory with prepared corpora.
set -eu
root=${1:?pass the prepared temporary directory}
export PYTHONPATH=src
unset HYBRIDSEARCH_INDEX_PATH HYBRIDSEARCH_MODEL_DIR
for name in build runs control; do test ! -e "$root/$name.jsonl"; done
for model in bge-m3 jina-code e5-small; do
    for corpus in trees p0 p1 p12; do
        python evaluation/profiles/build.py "$root" "$model" "$corpus" >> "$root/build.jsonl"
    done
done
for corpus in trees p0 p1 p12; do
    python evaluation/profiles/run.py "$root" "$corpus" >> "$root/runs.jsonl"
done
python evaluation/profiles/control.py "$root" > "$root/control.jsonl"
python evaluation/profiles/report.py "$root" > "$root/summary.json"
