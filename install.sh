#!/usr/bin/env bash
set -euo pipefail
unset CDPATH

usage() {
    cat <<'HELP'
Usage: bash install.sh [options]
  --version VERSION  Published application version (default: 0.1.3)
  --install-dir DIR  Installation directory (default: ~/.local/share/hybridsearch)
  --model-dir DIR    Use an existing host model instead of the shared Docker volume
  --bin-dir DIR      Command directory (default: ~/.local/bin)
  --no-model         Skip model installation and the default model mount
  --help             Show this help
HELP
}

fail() { printf 'hybridsearch: %s\n' "$*" >&2; exit 1; }

sha256() {
    if command -v sha256sum >/dev/null; then
        sha256sum < "$1"
    else
        shasum -a 256 < "$1"
    fi | awk '{print $1}'
}

# Only the installer writes to the model volume. The runtime sees ready/model.
model_container() {
    docker run --rm -i --pull=never --network=none --read-only --user 0:0 \
        --cap-drop=ALL --security-opt=no-new-privileges \
        --mount "type=volume,src=$model_volume,dst=/bundle" \
        --entrypoint /usr/local/bin/python3.13 "$image" -B -c "$model_setup" "$model" "$1"
}

prepare_model() {
    model_setup=$(cat <<'PYTHON'
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import uuid

model, action = sys.argv[1:]
expected = {
    "model/model_quantized.onnx": "16de7ea1146ca427e14938ec3e9abfdcaff0e6ac76434cd693ac35d761250bcb",
    "model/tokenizer.json": "249df0778f236f6ece390de0de746838ef25b9d6954b68c2ee71249e0a9d8fd4",
    "manifest.json": "381e7cefc58d5f303db2c378268c403cfb053fb968d71c9e07feac307b766482",
    "LICENSE": "587a673933425dbc36ec61268d3b954051b2d3ef3c9b322ede357976055ffdd5",
    "NOTICE": "778fac0385d4746160c8c94f2196f4af49c4bac5b23337394b64bc033f1d57c1",
}

def valid(root):
    for directory in (root, root / "model"):
        if directory.is_symlink() or not directory.is_dir() or directory.stat().st_mode & 5 != 5:
            return False
    if {p.name for p in (root / "model").iterdir()} != {"model_quantized.onnx", "tokenizer.json"}:
        return False
    for name, digest in expected.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_mode & 4:
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                return False
    return True

volume = Path("/bundle")
ready = volume / "ready"
lock = os.open(volume, os.O_RDONLY)
fcntl.flock(lock, fcntl.LOCK_EX)
if valid(ready):
    sys.exit(0)
if action == "check":
    sys.exit(10)

with tempfile.TemporaryDirectory(dir=volume) as temp:
    stage = Path(temp) / "bundle"
    (stage / "model").mkdir(parents=True)
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        for member in archive:
            name = member.name.removeprefix(model + "/")
            if name in expected and member.isfile():
                with (stage / name).open("xb") as output:
                    shutil.copyfileobj(archive.extractfile(member), output)
    if not valid(stage):
        sys.exit(11)
    if ready.exists() or ready.is_symlink():
        ready.rename(volume / ("incomplete-" + uuid.uuid4().hex))
    stage.rename(ready)
PYTHON
    )
    docker volume create "$model_volume" >/dev/null
    if model_container check </dev/null; then
        printf 'Verified existing volume %s\n' "$model_volume"
        return
    else
        result=$?
        [[ $result == 10 ]] || fail "Could not check $model_volume (exit $result)."
    fi

    legacy="$install_dir/models/$model"
    if [[ -f $legacy/model/model_quantized.onnx && -f $legacy/model/tokenizer.json &&
          -f $legacy/manifest.json && -f $legacy/LICENSE && -f $legacy/NOTICE ]]; then
        if COPYFILE_DISABLE=1 tar -cf - -C "$install_dir/models" \
            "$model"/{LICENSE,NOTICE,manifest.json,model/model_quantized.onnx,model/tokenizer.json} |
            model_container migrate; then
            printf 'Imported verified model from %s\n' "$legacy"
            return
        else
            result=$?
            [[ $result == 11 ]] || fail "Could not import the local model (exit $result)."
        fi
    fi

    url="https://github.com/labyla/hybrid-search/releases/download/model-$model/$model.tar.gz"
    curl -fsSL --retry 3 "$url" -o "$work/model.tar.gz"
    [[ $(sha256 "$work/model.tar.gz") == "$archive_sha" ]] || fail "Model archive SHA-256 mismatch."
    model_container install < "$work/model.tar.gz" || fail "Model installation failed."
}

install_hybridsearch() {
    version=0.1.3
    install_dir="$HOME/.local/share/hybridsearch"
    bin_dir="$HOME/.local/bin"
    model_dir=
    download=yes
    while (( $# )); do
        case "$1" in
            --help) usage; return ;;
            --no-model) download=no; shift; continue ;;
            --version|--install-dir|--bin-dir|--model-dir)
                [[ -n ${2:-} ]] || fail "Missing value for $1"
                case "$1" in
                    --version) version=${2#v} ;;
                    --install-dir) install_dir=$2 ;;
                    --bin-dir) bin_dir=$2 ;;
                    --model-dir) model_dir=$2 ;;
                esac
                shift 2 ;;
            *) fail "Unknown option: $1 (see --help)" ;;
        esac
    done

    case "$version" in
        0.1.3) digest=sha256:f623bf2d860d87f54560a4b2790f1ffd05609a6b863b0063fe2d87fc93e59076 ;;
        0.1.4)
            digest=$(curl -fsSL "https://github.com/labyla/hybrid-search/releases/download/v$version/IMAGE_DIGEST") ||
                fail "The release digest for $version is unavailable."
            [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]] || fail "Invalid release digest for $version."
            ;;
        *) fail "No pinned image for version $version" ;;
    esac
    image="ghcr.io/labyla/hybrid-search@$digest"
    model=bge-m3-int8-2b34e84df040034d4b9eabb62383a87c18955822
    archive_sha=3bde9d27e73a8b072b428d5c0c2c1e8cb73dbd01fda612a8f626ab052e0439d4
    docker info >/dev/null || fail "Docker is required. Check that the Docker engine is running."
    command -v sha256sum >/dev/null || command -v shasum >/dev/null || fail "Install sha256sum or shasum."
    mkdir -p -- "$install_dir" "$bin_dir"
    install_dir=$(cd -P -- "$install_dir" && pwd -P)
    bin_dir=$(cd -P -- "$bin_dir" && pwd -P)
    model_volume=
    if [[ -n $model_dir ]]; then
        model_dir=$(cd -P -- "$model_dir" && pwd -P) || fail "Check --model-dir."
    elif [[ $download == yes ]]; then
        model_volume="hybridsearch-model-$model"
    fi
    target="$bin_dir/hybridsearch"
    if [[ -e $target || -L $target ]]; then
        [[ -f $target && ! -L $target ]] && grep -qxF '# HybridSearch Docker wrapper' "$target" ||
            fail "$target already exists. Choose another --bin-dir."
    fi
    docker pull "$image"
    work=$(mktemp -d "$install_dir/.install.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
    if [[ -n $model_volume ]]; then
        prepare_model
    fi

    {
        printf '#!/usr/bin/env bash\n# HybridSearch Docker wrapper\n'
        printf 'image=%q\nmodel_dir=%q\nmodel_volume=%q\n' "$image" "$model_dir" "$model_volume"
        cat <<'WRAPPER'
set -euo pipefail
unset CDPATH
cwd=$(pwd -P)
project=
index_path=/state/index
while (( $# )); do
    case "$1" in
        --project|--model-dir|--index-path)
            option=$1
            if [[ -z ${2:-} ]]; then
                printf 'Missing value for %s\n' "$option" >&2
                exit 2
            fi
            value=$2
            shift 2 ;;
        --project=*|--model-dir=*|--index-path=*)
            option=${1%%=*}
            value=${1#*=}
            [[ -n $value ]] || { printf 'Missing value for %s\n' "$option" >&2; exit 2; }
            shift ;;
        *) break ;;
    esac
    case "$option" in
        --project) project=$value ;;
        --model-dir) model_dir=$value ;;
        --index-path) index_path=$value ;;
    esac
done

if [[ -n $project ]]; then
    project=$(cd -P -- "$project" && pwd -P) || exit 2
else
    project=$cwd
    while [[ ! -f $project/.hybridsearch.toml && ! -e $project/.git ]]; do
        if [[ $project == / ]]; then
            project=$cwd
            break
        fi
        project=${project%/*}
        project=${project:-/}
    done
fi

export LC_ALL=C
name=$(printf '%s' "${project##*/}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-//; s/-$//')
name=${name:0:32}
name=${name%-}
if command -v sha256sum >/dev/null; then
    hash=$(printf '%s' "$project" | sha256sum)
else
    hash=$(printf '%s' "$project" | shasum -a 256)
fi
id="${name:-project}-${hash:0:16}"
root="/worktrees/$id"
workdir=$root
if [[ $cwd == "$project/"* ]]; then
    workdir="$root${cwd#"$project"}"
fi
mounts=(--mount "type=bind,src=$project,dst=$root,readonly")
index_volume="hybridsearch-$id"
# Docker creates a missing named volume on mount, even for read-only commands.
if [[ ${1:-} == status ]]; then
    index_volume=$(docker volume ls -q --filter "name=^$index_volume$")
fi
if [[ -n $index_volume ]]; then
    mounts+=(--mount "type=volume,src=$index_volume,dst=/state")
fi
refresh=no
if [[ ${1:-} == search || ${1:-} == search-batch ]]; then
    previous=
    mode=hybrid
    for arg in "$@"; do
        [[ $arg != -- ]] || break
        if [[ $arg == --refresh ]]; then refresh=yes; fi
        if [[ $previous == --mode ]]; then
            mode=$arg
        elif [[ $arg == --mode=* ]]; then
            mode=${arg#--mode=}
        fi
        previous=$arg
    done
    if [[ $mode == bm25 && $refresh == no ]]; then
        model_dir=
        model_volume=
    fi
fi
if [[ -n $model_volume && ( ${1:-} == status || $refresh == yes ) ]]; then
    model_volume=$(docker volume ls -q --filter "name=^$model_volume$")
fi
if [[ -n $model_dir && -d $model_dir ]]; then
    model_dir=$(cd -P -- "$model_dir" && pwd -P)
    mounts+=(--mount "type=bind,src=$model_dir,dst=/model,readonly")
elif [[ -z $model_dir && -n $model_volume ]]; then
    mounts+=(--mount "type=volume,src=$model_volume,dst=/model,volume-subpath=ready/model,readonly")
fi
exec docker run --rm -i --pull=never --init --network=none --read-only \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777 \
    --workdir "$workdir" "${mounts[@]}" "$image" \
    --project "$root" --index-path "$index_path" "$@"
WRAPPER
    } > "$work/hybridsearch"
    bash -n "$work/hybridsearch"
    chmod 755 "$work/hybridsearch"
    mv -f "$work/hybridsearch" "$target"
    printf 'Installed HybridSearch %s at %s\n' "$version" "$target"
    case ":${PATH:-}:" in
        *":$bin_dir:"*) ;;
        *) printf 'Add the command directory to PATH with:\n  export PATH=%q:"$PATH"\n' "$bin_dir" ;;
    esac
}

install_hybridsearch "$@"
