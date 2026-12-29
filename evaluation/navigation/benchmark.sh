#!/bin/sh
set -eu
root=${1:?pass the directory with heldout and previous bge-m3 projects}
out=${2:?pass a fresh output directory}
mkdir "$out"
export PYTHONPATH=src
unset HYBRIDSEARCH_INDEX_PATH HYBRIDSEARCH_MODEL_DIR
for name in heldout trees p0 p1 p12; do
    python -u evaluation/navigation/measure.py "$root" "$name" >> "$out/runs.jsonl"
done
python evaluation/navigation/report.py "$out" > "$out/summary.json"
