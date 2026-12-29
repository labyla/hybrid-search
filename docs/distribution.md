# Distribution

HybridSearch ships as a Docker image verified on native Linux AMD64 and ARM64.
The Python wheel installs in a virtual environment and is also tested on
macOS 15 ARM64. The model archive follows its own release cycle.
[Release validation](release-0.1.3.md)

## Bash installer

The [quick start](../README.md#installation) uses Bash, Docker with volume subpath support, curl, tar and
`sha256sum` or `shasum`. On Windows run it inside WSL2 with Docker access.
For a custom installation, pass options after `bash -s --`.

```sh
curl -fsSL https://raw.githubusercontent.com/labyla/hybrid-search/main/install.sh |
  bash -s -- --version 0.1.4 --install-dir "$HOME/.local/share/hybridsearch" --bin-dir "$HOME/.local/bin"
```

The installer pins version 0.1.4 by digest. The Bash command stores the
image reference and model mount settings. Use `--no-model` for a wrapper
without a default model mount, or `--help` for all options. Plain BM25 searches
use an existing index without mounting weights.

Existing project and
model volumes keep their names. The wrapper runs `status` without creating
a missing index volume. A search with `--refresh` runs in one offline
container and mounts the configured model read-only if available, including
for BM25 since new chunks may need embeddings.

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

## Model volumes

The default installer shares one Docker named volume per full model revision
across projects on the same Docker engine. Each worktree keeps its own index.
The installer checks the downloaded archive's SHA-256 and streams it into a
temporary offline container using the published image. It verifies all five
files and their read permissions before renaming the staged directory to
`ready`. Only `ready/model` (ONNX weights and tokenizer) mounts at `/model`.
The manifest, license and notice stay in `ready/`. Rerunning the installer
checks the volume contents before deciding whether to download anything.

```sh
export HS_MODEL_VOLUME=hybridsearch-model-bge-m3-int8-2b34e84df040034d4b9eabb62383a87c18955822
docker volume ls --filter name=hybridsearch-
docker volume inspect "$HS_MODEL_VOLUME"
```

### Migrate or change revisions

Rerun the [installer](../README.md#installation) on the same Docker engine.
Repeat any custom `--install-dir` and `--bin-dir` options. The installer looks
for the previous bundle in `INSTALL_DIR/models/bge-m3-int8-REVISION/`.
A matching bundle imports directly. Incomplete or mismatched bundles require
a verified archive download. The installer leaves host files in place.
Keep the same project paths to reuse existing indexes without a rebuild.

When an installer pins a new revision, rerun it to provision a separate
volume. Update `HS_MODEL_VOLUME` for manual Docker and Compose runs.
A change to the actual model identity requires rebuilding affected indexes.
After switching every client and stopping containers using the old revision,
remove only the obsolete volume by its full name. Replace `OLD_REVISION`
with the old hash from the volume listing.

```sh
docker volume rm hybridsearch-model-bge-m3-int8-OLD_REVISION
```

### Custom host models

Use an existing host directory containing the tokenizer and ONNX files.
Pass it to the installer to persist the override, or before a CLI command
for a single invocation. Both mount it read-only and skip the shared model.

```sh
bash install.sh --model-dir "/path/to/custom/model"
hybridsearch --model-dir "/path/to/custom/model" index
```

## Model archive

For native installations or manual offline transfer, download the BGE-M3 INT8
archive and its `SHA256SUMS` from the independent model release.
Verify it before extraction. Use the inner
`model/` directory for `--model-dir`. The same read-only directory can be used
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
its release digest to pin the exact tested contents. The installer and the
commands below use the published image directly. First prepare the
[shared model volume](#model-volumes) with the installer.

```sh
export HS_IMAGE=ghcr.io/labyla/hybrid-search:0.1.4
export HS_PROJECT_DIR="$(cd /path/to/your/worktree && pwd -P)"
export HS_PROJECT_ID="$(python3 packaging/docker/project-id.py "$HS_PROJECT_DIR")"
export HS_MODEL_VOLUME=hybridsearch-model-bge-m3-int8-2b34e84df040034d4b9eabb62383a87c18955822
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

hs --mount "type=volume,src=$HS_MODEL_VOLUME,dst=/model,volume-subpath=ready/model,readonly" \
  "$HS_IMAGE" --project "/worktrees/$HS_PROJECT_ID" index --json
hs "$HS_IMAGE" --project "/worktrees/$HS_PROJECT_ID" search "statement_timeout" --mode bm25 --json
```

Mount the model for indexing, rebuilding, dense search and hybrid search. The
BM25 example opens the existing index without a model mount. All output and
exit-code contracts are those of the native CLI. [CLI reference](cli.md)

### Compose

The repository's `compose.yaml` uses the same mounts and isolation. With the
variables above, run the following from the directory containing the file.
Compose needs volume subpath support and an existing external model volume.
For BM25 without a model mount, use the wrapper or direct command above.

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
| `ready/model` in the shared model volume, or a custom host directory | `/model` |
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

## Build from source (developers)

To test local changes, run these commands from the repository root with
Docker Buildx. Use the same project and model settings as above.

```sh
docker buildx build --load -t hybridsearch:dev .
export HS_IMAGE=hybridsearch:dev
```

Use this image with the direct Docker or Compose examples. The installed
Bash wrapper always uses its pinned release image.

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

On a fresh offline engine, extract the verified archive and replace the
model mount in the direct Docker example with
`--mount "type=bind,src=/absolute/path/to/extracted/model,dst=/model,readonly"`.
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
.venv/bin/python -m pip install ./hybridsearch-0.2.0-py3-none-any.whl
# Offline equivalent after preparing and copying the wheelhouse:
.venv/bin/python -m pip install --no-index --find-links ./wheelhouse \
  ./hybridsearch-0.2.0-py3-none-any.whl
export HYBRIDSEARCH_MODEL_DIR=/absolute/path/to/extracted/model
.venv/bin/hybridsearch --project /path/to/your/worktree index --json
```

The wheel includes HybridSearch application code, its entry point and MIT
license. Runtime dependencies install separately. Native package use is
validated independently against the historical macOS ARM64 baseline.
[Python API](python-api.md) · [Historical baseline](../evaluation/baseline/README.md)

## Release validation and publication

Pushing a release tag authorizes publication once all required checks pass.
For a dry run, manually dispatch the corresponding workflow on the candidate
ref with the proposed `tag` input. Manual runs only upload Actions artifacts.

**Application.** Update `pyproject.toml`, refresh `uv.lock` and add a matching
changelog entry. From the prepared commit, push the matching `vX.Y.Z` tag.
For example, for version 0.2.0:

```sh
git tag v0.2.0
git push origin v0.2.0
```

The workflow validates the version, tests the macOS wheel and both native
Linux images, and assembles the checked manifests with SPDX SBOM and
provenance. It copies those manifests to GHCR, verifies the registry digest,
then publishes the wheel, digest, release notes and checksums on GitHub.

**Model.** For a new model revision, push `model-bge-m3-int8-<revision>`
using the full revision pinned in `packaging/model-manifest.json`. The
independent workflow verifies the archive and checksums before publishing
the model release on GitHub.

For a local assembly dry run, place the two pipeline outputs under
`<inputs>/amd64` and `<inputs>/arm64` and run
`python3 packaging/docker/oci.py combine <inputs> <new-oci-directory>`.
The local `HS_ALLOW_EMULATION=1` and `--allow-emulation` switches are for
compatibility checks. The release workflow requires native receipts.
[Application release workflow](../.github/workflows/release.yml) · [Model release workflow](../.github/workflows/model-release.yml)

## Updates and rollback

For the first upgrade from 0.1.4, use the 0.2.0 release installer with the same
directories and model options, or install the wheel with dependencies in a dedicated venv.
Starting in 0.2.0, run the following commands separately as needed.

```sh
hybridsearch version
hybridsearch update --check
hybridsearch update
hybridsearch update --version 0.2.0
hybridsearch rollback
```

Update checks contact GitHub. Updates trust the repository's HTTPS release and
compare downloads against SHA256SUMS. Docker pulls by digest. Keep the previous
image for local rollback. The wrapper saves one previous command beside the
executable. Stop other projects' daemons first. Run from the active project to
restart its daemon with the same options. Stop it manually before returning to 0.1.x.
Reinstall to upgrade again after returning to a legacy wrapper.

Native updates require pip and a dedicated non-editable virtual environment.
Both wheels must be available from GitHub, including for rollback. Only the
application wheel changes. A failed dependency or startup check triggers a
restore attempt. For new dependencies, use a fresh environment. Source checkouts
use Git and uv. Configuration, model files and indexes stay in place. Rollback
does not undo configuration changes or rebuilds. Restore compatible settings
before reopening an older index.
