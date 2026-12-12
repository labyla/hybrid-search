# Distribution

HybridSearch ships as a Docker image verified on native Linux AMD64 and ARM64.
The Python wheel installs in a virtual environment and is also tested on
macOS 15 ARM64. The model archive follows its own release cycle.
[Release validation](release-0.1.3.md)

## Bash installer

The [quick start](../README.md#installation) uses Bash, Docker, curl, tar and
`sha256sum` or `shasum`. On Windows run it inside WSL2 with Docker access.
For a custom installation, pass options after `bash -s --`.

```sh
curl -fsSL https://raw.githubusercontent.com/labyla/hybrid-search/main/install.sh |
  bash -s -- --version 0.1.3 --install-dir "$HOME/.local/share/hybridsearch" --bin-dir "$HOME/.local/bin"
```

The installer pins version 0.1.3 by digest. It stores the model under
`INSTALL_DIR/models/bge-m3-int8-REVISION/model` and records the image and
model path in the installed Bash command. Use `--model-dir DIR` to select
the directory containing the ONNX file and tokenizer. A repeat install
verifies both files and skips the download when they match. Use
`--no-model` for an existing index with BM25 or `--help` for all options.

The wrapper uses the nearest ancestor (including the current directory)
containing a `.git` file or directory or a `.hybridsearch.toml` file.
It falls back to the current directory. Global `--project` and `--model-dir`
take host paths before the command. The wrapper resolves symlinks and
uses the same project ID and volume as the Docker example below.
For each returned source, replace `/worktrees/<id>` with the canonical
host project directory. See [paths and permissions](#paths-permissions-and-locking).

Use relative file arguments inside the mounted project. The working directory
tracks your current subdirectory, or the project root when invoked from outside.
Absolute paths passed to subcommands and `--index-path` are container paths.
Keep custom indexes under the writable `/state/index/` directory.

```sh
hybridsearch --project "$HOME/Work Notes" index
hybridsearch --project "$HOME/Work Notes" search statement_timeout --mode bm25 --json
printf '%s\n' '["redis","connection timeout"]' | hybridsearch search-batch --input -
```

## Model archive

Download the BGE-M3 INT8 archive and its `SHA256SUMS` from the independent model
release. Verify the archive before extraction. It contains a manifest with the
source revision, per-file hashes, tokenizer, weights, and license. Use the inner
`model/` directory as `HS_MODEL_DIR`. The same read-only directory can be used
by several worktrees. A previously prepared local model directory also works
if it contains the files specified by the embedding settings.
[Model settings](local-models.md) · [Baseline assets](../evaluation/baseline/README.md)

```sh
shasum -a 256 -c SHA256SUMS
tar -xf bge-m3-int8-2b34e84df040034d4b9eabb62383a87c18955822.tar.gz
```

## Run with Docker

The commands below assume Docker Engine with `docker compose` available when
using the Compose example. Pull the approved image version on a connected
computer or load it from an offline archive. Replace the image reference with
its release digest to pin the exact tested contents. To try the distribution
from a source checkout before a registry release, build for your local engine
using `docker buildx build --load -t hybridsearch:0.1.3 .` and set
`HS_IMAGE=hybridsearch:0.1.3` in place of the registry image.

```sh
export HS_IMAGE=ghcr.io/labyla/hybrid-search:0.1.3
export HS_PROJECT_DIR="$(cd /path/to/your/worktree && pwd -P)"
export HS_PROJECT_ID="$(python3 packaging/docker/project-id.py "$HS_PROJECT_DIR")"
export HS_MODEL_DIR=/absolute/path/to/extracted/model
docker pull "$HS_IMAGE"
docker volume create "hybridsearch-$HS_PROJECT_ID"
```

The Python helper is used only to compute the ID on the host. You can also
assign a stable ID of lowercase letters, digits and hyphens, unique for each
physical project or Git worktree. The helper resolves symlink aliases, then
combines a sanitized directory name with 16 hex digits of the SHA-256 of the
canonical host path. Moving the worktree gives it a new derived ID and a new index location.

```sh
hs() {
  docker run --rm -i --pull=never --init --network=none --read-only \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777 \
    --mount "type=bind,src=$HS_PROJECT_DIR,dst=/worktrees/$HS_PROJECT_ID,readonly" \
    --mount "type=volume,src=hybridsearch-$HS_PROJECT_ID,dst=/state" \
    "$@"
}

hs --mount "type=bind,src=$HS_MODEL_DIR,dst=/model,readonly" \
  "$HS_IMAGE" --project "/worktrees/$HS_PROJECT_ID" index --json
hs "$HS_IMAGE" --project "/worktrees/$HS_PROJECT_ID" search "statement_timeout" --mode bm25 --json
```

Mount the model for indexing, rebuilding, dense search and hybrid search. The
BM25 example opens the existing index without a model mount. All output and
exit-code contracts are those of the native CLI. [CLI reference](cli.md)

### Compose

The repository's `compose.yaml` uses the same mounts and isolation. With the
variables above, run the following from the directory containing the file.
For a BM25 run without a model bind, use the direct command above.

```sh
docker compose run --rm -T hybridsearch index --json
docker compose run --rm -T hybridsearch search "cache eviction" --json
printf '%s\n' '["redis","statement_timeout"]' |
  docker compose run --rm -T hybridsearch search-batch --input - --json
```

### Paths, permissions and locking

| Location on the host | Location in the container |
|---|---|
| Canonical worktree root | `/worktrees/$HS_PROJECT_ID` |
| Extracted model directory | `/model` |
| Docker named volume `hybridsearch-$HS_PROJECT_ID` | `/state`, with the index in `/state/index` |

If JSON reports `/worktrees/<id>/docs/setup.md`, open
`$HS_PROJECT_DIR/docs/setup.md` on the host. Use paths relative to the project
or container paths in project TOML. The image's environment selects the named
volume and model paths ahead of TOML defaults. Each root addressed by the CLI
must be visible inside the container.

The image runs as UID/GID `10001:10001`. Grant it read access to source and
model files and traversal access to their directories. On SELinux hosts also
ensure the bind paths allow access by containers. Select a dedicated project
root and keep sensitive data outside bind mounts. Docker initializes new
volumes with an index directory owned by the runtime user. Preserve valid
project paths and use their canonical filesystem spelling when deriving IDs. `/tmp` is an
in-memory writable area for transient state, including the Milvus Lite
Unix socket. `--init` forwards signals and reaps children. The image uses
SIGINT for cooperative cleanup when stopped with `docker stop`.

A Python session or batch holds an exclusive lock on its index until exit.
Another operation against the same volume fails with code 5. Separate worktrees
can run concurrently when they use separate named volumes. Use short sessions
and retry after the lock holder exits. Bind mounts that expose a native index
to a container are unsupported. To migrate a native index, attach a new
named volume and run `index` from the source files.

Inspect a volume with `docker volume inspect "hybridsearch-$HS_PROJECT_ID"`.
Removing the volume with `docker volume rm "hybridsearch-$HS_PROJECT_ID"`
discards the derived index. Stop any command using it first. To replace the
active index while retaining a valid previous generation on failure, use
`rebuild` within the same volume with the model attached.

## Transfer to an offline host

Pull the platform needed by the destination on a connected machine.
Export that platform, transport it and the separate model archive, and verify
the transferred files before use.

```sh
platform=linux/arm64 # use linux/amd64 for an x86-64 Docker engine
docker pull --platform "$platform" "$HS_IMAGE"
docker image save --platform "$platform" -o hybridsearch-docker.tar "$HS_IMAGE"
shasum -a 256 hybridsearch-docker.tar > hybridsearch-docker.tar.sha256
# On the offline host:
shasum -a 256 -c hybridsearch-docker.tar.sha256
docker load -i hybridsearch-docker.tar
```

Keep `--pull=never` or the Compose `pull_policy: never` and `--network=none`
for application runs. The workspace files and volume stay on the offline
host. Current versions of the Docker client and engine support
`docker image save --platform`.

## Install the wheel

Use Python 3.13 for the release-tested environment. Install the downloaded
wheel in a fresh virtual environment. For offline installation, first prepare
a platform-specific wheelhouse containing the locked runtime dependencies,
then transfer it along with the application wheel.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install ./hybridsearch-0.1.3-py3-none-any.whl
# Offline equivalent after preparing and copying the wheelhouse:
.venv/bin/python -m pip install --no-index --find-links ./wheelhouse \
  ./hybridsearch-0.1.3-py3-none-any.whl
export HYBRIDSEARCH_MODEL_DIR=/absolute/path/to/extracted/model
.venv/bin/hybridsearch --project /path/to/your/worktree index --json
```

The wheel includes HybridSearch application code, its entry point and MIT
license. Runtime dependencies install separately. Native package use is
validated independently against the historical macOS ARM64 baseline.
[Python API](python-api.md) · [Historical baseline](../evaluation/baseline/README.md)

## Release validation and publication

1. Update `pyproject.toml`, refresh `uv.lock` and write the matching changelog.
   Validate the version using
   `python3 packaging/artifacts.py check-tag --tag v0.1.3`.
2. Run `packaging/docker/pipeline.sh <amd64|arm64> <output>` on each corresponding
   native Docker engine. The pipeline builds the OCI archive with SPDX SBOM and
   provenance, loads it, tests the installed image with the network disabled,
   compares it against the pinned MemSearch, and retains its exact digest.
   Its test inputs are acquired at build time or supplied locally using
   `HS_MODEL_SOURCE` and `HS_UPSTREAM`.
3. Verify that the default branch contains the HybridSearch **Application
   release** workflow, then dispatch it on the candidate branch with the
   intended version tag as input for a hosted dry run. The two native
   Linux jobs and the macOS wheel job must pass. The workflow
   collects the two checked OCI archives and assembles their original
   manifests and attestations. It uploads checksummed artifacts for review.
4. Following release authorization, arrange the repository's
   `HYBRIDSEARCH_PUBLISH_APP=true` setting and push the matching version tag.
   The tag workflow copies the checked manifests into GHCR, verifies the
   registry digest, and publishes the GitHub release with the wheel and
   checksums. The publication jobs never rebuild images.

For a local assembly dry run, place the two pipeline outputs under
`<inputs>/amd64` and `<inputs>/arm64` and run
`python3 packaging/docker/oci.py combine <inputs> <new-oci-directory>`.
The local `HS_ALLOW_EMULATION=1` and `--allow-emulation` switches are for
compatibility checks. The release workflow requires native receipts.
The model workflow remains independent of application version tags.
[Application release workflow](../.github/workflows/release.yml) · [Model release workflow](../.github/workflows/model-release.yml)
