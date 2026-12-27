#!/usr/bin/env bash
set -eu
base="$(cd -- "$(dirname -- "$0")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
if [[ ${1:-} == --tour ]]; then
    shift
    exec "$base/.tools/isaac-view/bin/python" "$base/film_greenhouse.py" "$@"
fi
if [[ ${1:-} == --replay ]]; then
    shift
    exec "$base/.tools/isaac-view/bin/python" "$base/replay_canopy.py" "$@"
fi
exec "$base/.tools/isaac-view/bin/python" "$base/view.py" "$@"
