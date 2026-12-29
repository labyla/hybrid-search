#!/bin/sh
set -eu
: "${TS_ROOT:?Prepared source directories and Linux grammar wheels required}"
: "${TS_ID:?Use a unique lowercase run suffix}"
: "${TS_OUT:?Set a new results directory}"
mkdir "$TS_OUT"
export HS_IMAGE=ghcr.io/labyla/hybrid-search@sha256:950597351112924e924eee2f1277f8649bbf8d99ce36543959c9475675723532
tree_compose() {
  docker compose -p "$HS_PROJECT_ID" run --rm -T --no-deps \
    -v "$PWD/src/hybridsearch:/opt/hybridsearch/hybridsearch:ro" \
    -v "$PWD/evaluation/trees:/bench:ro" -v "$TS_ROOT/linux:/ts:ro" \
    -e PYTHONPATH=/ts:/opt/hybridsearch --entrypoint /usr/local/bin/python3.13 hybridsearch "$@"
}
for rep in 0 1 2; do
  order="tree full"
  if [ "$rep" = 1 ]; then order="full tree"; fi
  for tree in $order; do
    export HS_PROJECT_DIR="$TS_ROOT/$tree" HS_PROJECT_ID="trees-$tree-$TS_ID"
    if [ "$rep" = 0 ] && [ "${TS_READY:-0}" = 0 ]; then
      tree_compose -m hybridsearch index --json
    fi
    tree_compose -u /bench/run.py "$rep" >> "$TS_OUT/runs.jsonl"
  done
done
