#!/bin/sh
set -eu
launcher=$0
while [ -L "$launcher" ]; do
    target=$(/usr/bin/readlink "$launcher")
    case "$target" in
        /*) launcher=$target ;;
        *) launcher=$(/usr/bin/dirname "$launcher")/$target ;;
    esac
done
bundle=$(CDPATH= cd -- "$(/usr/bin/dirname "$launcher")" && pwd -P)
exec "$bundle/runtime/bin/python3.13" -I -B -m hybridsearch "$@"
