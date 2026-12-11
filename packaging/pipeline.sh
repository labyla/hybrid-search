#!/bin/bash
# Prepare inputs online or from a populated uv cache. Application tests run offline.
set -euo pipefail

repo=$(cd -- "$(dirname "$0")/.." && pwd -P)
cd "$repo"
mode=${1:?Usage: pipeline.sh ci|ci-runner|model OUT [TAG]}
out=$(/usr/bin/python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${2:?Output directory}")
tag=${3:-}
if [[ $(uname -m) != arm64 || $(sw_vers -productVersion) != 15.* ]]; then
    echo "The release pipeline requires macOS 15 ARM64." >&2
    exit 1
fi
work=$(mktemp -d /private/tmp/hs-pipeline.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
unset PYTHONPATH
uv python install 3.13.13
host=$(uv python find --managed-python 3.13.13)
artifact="$repo/packaging/artifacts.py"
read -r wheel model_bundle model_tag upstream_sha <<< "$("$host" -B "$artifact" names)"
profile='(version 1) (allow default) (deny network* (remote ip)) (deny network-bind (local ip))'
mkdir -p "$out"

case "$mode" in
    ci|ci-runner) ;;
    model)
        if [[ "$tag" != "$model_tag" ]]; then echo "Tag does not match the model revision." >&2; exit 1; fi
        ;;
    *) echo "Unknown pipeline mode: $mode" >&2; exit 1 ;;
esac

assets=baseline-assets
if [[ "$mode" == model ]]; then assets=assets; fi
if [[ -n ${HS_MODEL_SOURCE:-} ]]; then
    "$host" -B "$artifact" "$assets" --out "$work/model" --source "$HS_MODEL_SOURCE"
else
    "$host" -B "$artifact" "$assets" --out "$work/model"
fi
uv lock --check
uv build --wheel --python "$host" --out-dir "$work"
"$host" -B "$artifact" verify-wheel --out "$work/$wheel"
uv venv --python "$host" "$work/venv"
test_python="$work/venv/bin/python"
if [[ "$mode" == model ]]; then
    uv export --locked --no-dev --no-emit-project -o "$work/runtime.txt" >/dev/null
    uv pip sync --require-hashes --python "$test_python" "$work/runtime.txt"
else
    uv export --locked --no-emit-project -o "$work/test.txt" >/dev/null
    uv pip sync --require-hashes --python "$test_python" "$work/test.txt"
fi
uv pip install --offline --no-deps --python "$test_python" "$work/$wheel"
uv pip check --python "$test_python"

if [[ "$mode" == model ]]; then
    "$host" -B "$artifact" model --out "$out" --tag "$tag" --source "$work/model"
    "$host" -B "$artifact" verify-model --out "$out"
    /usr/bin/tar -xzf "$out/$model_bundle.tar.gz" -C "$work"
    /usr/bin/sandbox-exec -p "$profile" "$test_python" -I -B "$repo/packaging/smoke.py" \
        "$work/venv/bin/hybridsearch" "$work/$model_bundle/model" "$work/$model_bundle/manifest.json"
    exit 0
fi

upstream=${HS_UPSTREAM:-"$work/memsearch"}
if [[ -z ${HS_UPSTREAM:-} ]]; then
    git init -q "$upstream"
    git -C "$upstream" fetch --quiet --depth=1 https://github.com/zilliztech/memsearch.git "$upstream_sha"
    git -C "$upstream" checkout --quiet --detach FETCH_HEAD
fi

baseline="$repo/evaluation/baseline/upstream-9cc2d70-macos-arm64.json"
if [[ "$mode" == ci-runner ]]; then
    baseline="$out/upstream-macos-arm64.json"
    uv pip install --require-hashes --no-deps --python "$test_python" \
        -r "$repo/packaging/docker/upstream-requirements.txt"
    /usr/bin/sandbox-exec -p "$profile" "$test_python" -B "$repo/evaluation/upstream_baseline.py" \
        --upstream "$upstream" --model-dir "$work/model" --output "$baseline"
fi
export HYBRIDSEARCH_TEST_MODEL_DIR="$work/model"
(
    cd "$work"
    "$test_python" -I -B -c 'import hybridsearch, sys; from pathlib import Path; assert Path(hybridsearch.__file__).is_relative_to(Path(sys.prefix))'
    /usr/bin/sandbox-exec -p "$profile" "$test_python" -I -B -m pytest -q -p no:cacheprovider \
        -c "$repo/pyproject.toml" "$repo/tests" --cov=hybridsearch
    /usr/bin/sandbox-exec -p "$profile" "$test_python" -B "$repo/evaluation/compare.py" \
        --upstream "$upstream" --model-dir "$work/model" --baseline "$baseline"
)
cp "$work/$wheel" "$out/$wheel"
