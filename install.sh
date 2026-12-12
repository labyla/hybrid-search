#!/usr/bin/env bash
set -euo pipefail
unset CDPATH

usage() {
    cat <<'HELP'
Usage: bash install.sh [options]
  --version VERSION  Published application version (default: 0.1.3)
  --install-dir DIR  Installation directory (default: ~/.local/share/hybridsearch)
  --model-dir DIR    Directory for ONNX weights and tokenizer (default: INSTALL_DIR/models/bge-m3-int8-REVISION/model)
  --bin-dir DIR      Command directory (default: ~/.local/bin)
  --no-model         Skip the model download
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
    model_dir=${model_dir:-"$install_dir/models/$model/model"}
    [[ $model_dir == /* ]] || model_dir="$(pwd -P)/$model_dir"
    target="$bin_dir/hybridsearch"
    if [[ -e $target || -L $target ]]; then
        [[ -f $target && ! -L $target ]] && grep -qxF '# HybridSearch Docker wrapper' "$target" ||
            fail "$target already exists. Choose another --bin-dir."
    fi
    docker pull "$image"
    work=$(mktemp -d "$install_dir/.install.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
    if [[ $download == yes ]]; then
        if [[ -f $model_dir/model_quantized.onnx && -f $model_dir/tokenizer.json ]] &&
           [[ $(sha256 "$model_dir/model_quantized.onnx") == 16de7ea1146ca427e14938ec3e9abfdcaff0e6ac76434cd693ac35d761250bcb ]] &&
           [[ $(sha256 "$model_dir/tokenizer.json") == 249df0778f236f6ece390de0de746838ef25b9d6954b68c2ee71249e0a9d8fd4 ]]; then
            printf 'Model already verified at %s\n' "$model_dir"
        else
            for file in model_quantized.onnx tokenizer.json; do
                [[ ! -e $model_dir/$file && ! -L $model_dir/$file ]] ||
                    fail "Different or incomplete model in $model_dir. Choose a new --model-dir."
            done
            url="https://github.com/labyla/hybrid-search/releases/download/model-$model/$model.tar.gz"
            curl -fsSL --retry 3 "$url" -o "$work/model.tar.gz"
            [[ $(sha256 "$work/model.tar.gz") == "$archive_sha" ]] || fail "Model archive SHA-256 mismatch."
            tar -xzf "$work/model.tar.gz" -C "$work"
            mkdir -p "$model_dir" "$install_dir/models/$model"
            cp "$work/$model/"{manifest.json,NOTICE,LICENSE} "$install_dir/models/$model/"
            cp "$work/$model/model/"{model_quantized.onnx,tokenizer.json} "$model_dir/"
        fi
    fi

    {
        printf '#!/usr/bin/env bash\n# HybridSearch Docker wrapper\n'
        printf 'image=%q\nmodel_dir=%q\n' "$image" "$model_dir"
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
mounts=(--mount "type=bind,src=$project,dst=$root,readonly"
        --mount "type=volume,src=hybridsearch-$id,dst=/state")
if [[ -d $model_dir ]]; then
    model_dir=$(cd -P -- "$model_dir" && pwd -P)
    mounts+=(--mount "type=bind,src=$model_dir,dst=/model,readonly")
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
