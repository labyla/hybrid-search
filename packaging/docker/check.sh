#!/usr/bin/env bash
# Test the installed runtime, using mounted test-only inputs and dependencies.
set -euo pipefail

repo=$(cd -- "$(dirname "$0")/../.." && pwd -P)
arch=${1:?Usage: check.sh ARCH IMAGE OUT}
image=${2:?Image}
out=${3:?Report directory}
model=${HS_MODEL_SOURCE:?Set HS_MODEL_SOURCE to the baseline model directory}
upstream=${HS_UPSTREAM:?Set HS_UPSTREAM to the pinned upstream checkout}
expected=9cc2d70ad467692cc32102b240724ada4e969969

engine_arch=$(docker info --format '{{.Architecture}}')
case "$engine_arch" in aarch64|arm64) engine_arch=arm64 ;; x86_64|amd64) engine_arch=amd64 ;; esac
if [[ "$arch" != "$engine_arch" && ${HS_ALLOW_EMULATION:-0} != 1 ]]; then
    echo "$arch acceptance requires a native Docker engine. Set HS_ALLOW_EMULATION=1 for a local compatibility check." >&2
    exit 1
fi
test "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")" = "linux/$arch"
test "$(git -C "$upstream" rev-parse HEAD)" = "$expected"
git -C "$upstream" diff --exit-code "$expected" -- src/memsearch pyproject.toml uv.lock

work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
id="hs-check-$(basename "$work" | tr '[:upper:]' '[:lower:]')"
volume="$id-index"
other="$id-other"
holder="$id-holder"
cleanup() {
    docker rm -f "$holder" >/dev/null 2>&1 || true
    docker volume rm "$volume" "$other" >/dev/null 2>&1 || true
    rm -rf -- "$work"
}
trap cleanup EXIT
mkdir -p "$out" "$work/deps" "$work/fixture"
out=$(cd "$out" && pwd -P)
chmod 755 "$work"
cp -R "$repo/evaluation/fixtures/technical/." "$work/fixture/"
ln -s en/redis.md "$work/fixture/relative.md"
ln -s /model/tokenizer.json "$work/fixture/outside.md"
shasum -a 256 "$model/model_quantized.onnx" "$model/tokenizer.json" > "$out/model.before"
find "$work/fixture" -type f -exec shasum -a 256 {} + | sort > "$out/source.before"
uv export --locked --only-dev --no-emit-project --no-emit-package ruff -o "$work/test.txt" >/dev/null
python_image=python:3.13.13-slim-bookworm@sha256:355bfa66770995d7e9a0da4b3473b44d0cb451f6b56f5615ad9c39e3c4eca03f
docker run --rm --platform "linux/$arch" --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --mount "type=bind,src=$work,dst=/prep" \
    --mount "type=bind,src=$repo/packaging/docker/upstream-requirements.txt,dst=/upstream.txt,readonly" \
    "$python_image" python -m pip --disable-pip-version-check install --no-cache-dir --require-hashes \
    --only-binary=:all: --target /prep/deps -r /prep/test.txt -r /upstream.txt > "$out/test-dependencies.log"

docker volume create "$volume" >/dev/null
docker volume create "$other" >/dev/null
base=(--platform "linux/$arch" --pull=never --init --network none --read-only --cap-drop=ALL
      --security-opt=no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,nodev,size=1g,mode=1777)
script_mount=(--mount "type=bind,src=$repo/packaging/docker,dst=/checks,readonly")
model_mount=(--mount "type=bind,src=$model,dst=/model,readonly")
project_mount=(--mount "type=bind,src=$work/fixture,dst=/worktrees/audit,readonly")
index_mount=(--mount "type=volume,src=$volume,dst=/state")

run_cli() {
    local mount="$1"
    shift
    if [[ "$mount" == model ]]; then
        docker run --rm -i "${base[@]}" "${model_mount[@]}" "${project_mount[@]}" "${index_mount[@]}" \
            "$image" --project /worktrees/audit "$@"
    else
        docker run --rm -i "${base[@]}" "${project_mount[@]}" "${index_mount[@]}" \
            "$image" --project /worktrees/audit "$@"
    fi
}

license_sha=$(shasum -a 256 "$repo/LICENSE" | awk '{print $1}')
docker run --rm "${base[@]}" "${script_mount[@]}" --env "HS_LICENSE_SHA256=$license_sha" \
    --entrypoint /usr/local/bin/python3.13 "$image" /checks/runtime-check.py | tee "$out/runtime.log"
run_cli model index --json > "$out/index.json"
run_cli model index --json > "$out/unchanged-index.json"
jq -e '.data.indexed_chunks == 16' "$out/index.json" >/dev/null
jq -e '.data.indexed_chunks == 0' "$out/unchanged-index.json" >/dev/null
run_cli model rebuild --json > "$out/rebuild.json"
jq -e '.data.published and .data.indexed_chunks == 16' "$out/rebuild.json" >/dev/null
for mode in dense hybrid bm25; do
    mount=model
    if [[ "$mode" == bm25 ]]; then mount=without-model; fi
    run_cli "$mount" search redis --mode "$mode" --json > "$out/$mode.json"
    run_cli "$mount" search-batch --input - --mode "$mode" --json \
        <<<'["redis","statement_timeout","redis"]' > "$out/batch-$mode.json"
    jq -e --slurpfile single "$out/$mode.json" \
        '(.data.results | length == 3) and .data.results[0] == .data.results[2] and
        (.data.results[0].hits | length > 0) and .data.results[0].hits == $single[0].data.hits' \
        "$out/batch-$mode.json" >/dev/null
done
chunk=$(jq -er '.data.hits[0].chunk_hash' "$out/bm25.json")
run_cli without-model expand "$chunk" --json > "$out/expand.json"
jq -e '.data.source | startswith("/worktrees/audit/")' "$out/expand.json" >/dev/null

status=0
docker run --rm "${base[@]}" \
    --mount "type=bind,src=$work/fixture,dst=/worktrees/another,readonly" "${index_mount[@]}" \
    "$image" --project /worktrees/another stats --json > "$out/foreign.stdout" 2> "$out/foreign.stderr" || status=$?
test "$status" = 4
status=0
docker run --rm "${base[@]}" "${project_mount[@]}" --mount "type=volume,src=$other,dst=/state" \
    "$image" --project /worktrees/audit stats --json > "$out/empty.stdout" 2> "$out/empty.stderr" || status=$?
test "$status" = 4

docker run -d --name "$holder" "${base[@]}" "${script_mount[@]}" "${project_mount[@]}" "${index_mount[@]}" \
    --entrypoint /usr/local/bin/python3.13 "$image" /checks/lifecycle.py >/dev/null
for _ in {1..100}; do
    if docker logs "$holder" 2>/dev/null | grep -qx locked; then break; fi
    sleep .1
done
docker logs "$holder" 2>/dev/null | grep -qx locked
status=0
run_cli without-model stats --json > "$out/busy.stdout" 2> "$out/busy.stderr" || status=$?
test "$status" = 5
docker stop --timeout 15 "$holder" >/dev/null
test "$(docker inspect --format '{{.State.ExitCode}}' "$holder")" = 130
docker logs "$holder" > "$out/lifecycle.log" 2>&1
grep -qx reaped "$out/lifecycle.log"
run_cli without-model stats --json > "$out/reopened.json"
jq -e '.data.indexed_chunks == 16' "$out/reopened.json" >/dev/null

shasum -a 256 -c "$out/model.before" >/dev/null
find "$work/fixture" -type f -exec shasum -a 256 {} + | sort > "$out/source.after"
cmp "$out/source.before" "$out/source.after"

docker run --rm "${base[@]}" "${model_mount[@]}" \
    --mount "type=bind,src=$work/deps,dst=/test-deps,readonly" \
    --mount "type=bind,src=$repo/tests,dst=/tests,readonly" \
    --mount "type=bind,src=$repo/evaluation,dst=/evaluation,readonly" \
    --mount "type=bind,src=$repo/pyproject.toml,dst=/pyproject.toml,readonly" \
    --env PYTHONPATH=/opt/hybridsearch:/test-deps --env HYBRIDSEARCH_TEST_MODEL_DIR=/model \
    --entrypoint /bin/sh "$image" -eu -c '
        unset HYBRIDSEARCH_INDEX_PATH HYBRIDSEARCH_MODEL_DIR
        python=/usr/local/bin/python3.13
        "$python" -m pytest -q -c /pyproject.toml -p no:cacheprovider --basetemp=/tmp/pytest --junitxml=/tmp/tests.xml /tests
        "$python" -c "import xml.etree.ElementTree as E; s=E.parse(\"/tmp/tests.xml\").getroot().find(\"testsuite\"); assert int(s.get(\"tests\"))>=150 and s.get(\"skipped\")==\"0\", s.attrib"
    ' | tee "$out/pytest.log"

docker run --rm "${base[@]}" "${model_mount[@]}" "${script_mount[@]}" \
    --mount "type=bind,src=$work/deps,dst=/test-deps,readonly" \
    --mount "type=bind,src=$repo/evaluation,dst=/evaluation,readonly" \
    --mount "type=bind,src=$upstream,dst=/upstream,readonly" \
    --env PYTHONPATH=/opt/hybridsearch:/test-deps:/evaluation:/upstream/src \
    --entrypoint /usr/local/bin/python3.13 "$image" /checks/parity.py | tee "$out/parity.log"

printf 'Validated linux/%s using %s Docker engine\n' "$arch" "$engine_arch" | tee "$out/platform.log"
