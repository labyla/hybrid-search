#!/usr/bin/env bash
# Build, load and test the same attested OCI archive. This command never publishes.
set -euo pipefail

repo=$(cd -- "$(dirname "$0")/../.." && pwd -P)
cd "$repo"
arch=${1:?Usage: pipeline.sh amd64|arm64 OUT}
case "$arch" in amd64|arm64) ;; *) echo "Unsupported platform: $arch" >&2; exit 2 ;; esac
out=${2:?Output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
if [[ -f "$out/receipt.json" ]]; then
    echo "Use a fresh output directory for each run." >&2
    exit 2
fi
python=${HS_BUILD_PYTHON:-python3}
engine=$(docker info --format '{{.Architecture}}')
case "$engine" in aarch64|arm64) engine=arm64 ;; x86_64|amd64) engine=amd64 ;; esac
execution=native
if [[ "$engine" != "$arch" ]]; then
    if [[ ${HS_ALLOW_EMULATION:-0} != 1 ]]; then
        echo "Native Docker engine required for linux/$arch acceptance." >&2
        exit 1
    fi
    execution=emulated
fi

work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
trap 'rm -rf -- "$work"' EXIT
chmod 755 "$work"
if [[ -z ${HS_MODEL_SOURCE:-} ]]; then
    "$python" -B packaging/artifacts.py baseline-assets --out "$work/model"
    export HS_MODEL_SOURCE="$work/model"
fi
if [[ -z ${HS_UPSTREAM:-} ]]; then
    export HS_UPSTREAM="$work/upstream"
    git init -q "$HS_UPSTREAM"
    git -C "$HS_UPSTREAM" fetch --quiet --depth=1 https://github.com/zilliztech/memsearch.git \
        9cc2d70ad467692cc32102b240724ada4e969969
    git -C "$HS_UPSTREAM" checkout --quiet --detach FETCH_HEAD
fi

image="hybridsearch:verified-$arch"
scanner=docker.io/docker/buildkit-syft-scanner@sha256:a190379321cf51fba8c284a1834555b55e7bf58d577d574db23370461defc430
docker buildx build --platform "linux/$arch" --tag "$image" --provenance=mode=min \
    --attest "type=sbom,generator=$scanner" --output "type=oci,compression=gzip,dest=$out/image.oci.tar" .
docker load -i "$out/image.oci.tar"
loaded=$(docker image inspect --format '{{.Id}}' "$image")
# Verify digests and attestations before running the container contents.
"$python" -B packaging/docker/oci.py receipt "$out/image.oci.tar" "$arch" "$loaded" "$execution" > "$work/receipt.json"
packaging/docker/check.sh "$arch" "$loaded" "$out/checks"
# Only successful runs receive a publication receipt.
cp "$work/receipt.json" "$out/receipt.json"
