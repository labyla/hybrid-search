# Repeat the evaluation

From the repository root, recompute metrics without a model or network using the checked-in logs and shared P1 scoring helpers.

```sh
python3 evaluation/trees/report.py | cmp - evaluation/trees/summary.json
```

To rerun on an ARM64 Docker host, first provision the local BGE-M3 model volume in compose.yaml and the image digest in measure.sh. Use a new directory and unique ID. Download source snapshots and the pinned Linux grammar wheels on a connected host. The container runs offline. On AMD64 replace aarch64 with x86_64 in the platform argument.

```sh
set -eu
export TS_ROOT=$(mktemp -d /private/tmp/hs-trees.XXXXXX)
export TS_ID=$(date +%s) TS_OUT="$TS_ROOT/raw"
python3 evaluation/trees/prepare.py "$TS_ROOT"
uv export --locked --no-dev --no-emit-project --no-hashes | grep '^tree-sitter' > "$TS_ROOT/deps.txt"
uv pip install --target "$TS_ROOT/linux" --only-binary=:all: --python-platform aarch64-manylinux_2_28 --python-version 3.13 -r "$TS_ROOT/deps.txt"
sh evaluation/trees/measure.sh
mkdir -p "$TS_ROOT/evaluation/trees" "$TS_ROOT/evaluation/p1"
cp evaluation/trees/queries.tsv evaluation/trees/report.py "$TS_ROOT/evaluation/trees/"
cp evaluation/p1/report.py "$TS_ROOT/evaluation/p1/"
ln -s "$TS_OUT" "$TS_ROOT/evaluation/trees/raw"
python3 "$TS_ROOT/evaluation/trees/report.py" > "$TS_ROOT/summary.json"
```

The recorded run used TS_ID=fhb5qf and built both indexes before timing with TS_READY=1. Each index resides in a separate named volume, hybridsearch-trees-tree-$TS_ID and hybridsearch-trees-full-$TS_ID. The two worktree IDs have equal length for JSON byte comparisons. The runner verifies query and source checksums, freshness and file count. Absolute source paths in the JSON array affect byte counts. The raw logs retain relative file ranges and numeric metrics only.
